/*
 * _vocal_cues_py.c — Zero-dependency CPython C-API extension wrapping vocal_cues.h.
 *
 * Accepts any PEP 3118 buffer (bytes int16 PCM, memoryview, array('f'), or NumPy float32/int16)
 * without importing numpy or onnxruntime, releases the GIL around every C99 inference step,
 * and shares one immutable read-only mmap vc_weights_t safely across concurrent threads.
 *
 * Apache-2.0 — Lumonopolis / vocal-cues
 */

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <stdio.h>
#include <windows.h>
#endif

#include "vocal_cues.h"

/* --- Aligned memory helpers --- */

static void *vc_py_alloc64(size_t sz) {
    if (sz == 0) return NULL;
    size_t padded = (sz + 63u) & ~(size_t)63u;
#if defined(_WIN32)
    return _aligned_malloc(padded, 64);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, padded) != 0) return NULL;
    return ptr;
#endif
}

static void vc_py_free64(void *ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

/* Compact 64-slot slab allocator eliminates per-stream OS page-rounding waste (e.g. 16 KiB macOS pages). */
#define VC_SLAB_SLOTS 64

typedef struct VcSlab {
    struct VcSlab *next;
    size_t slot_bytes;
    uint64_t free_mask;
    uint8_t *mem;
} VcSlab;

static VcSlab *g_slab_head = NULL;
#if !defined(_WIN32)
static pthread_mutex_t g_slab_mu = PTHREAD_MUTEX_INITIALIZER;
static inline void vc_slab_lock(void) { pthread_mutex_lock(&g_slab_mu); }
static inline void vc_slab_unlock(void) { pthread_mutex_unlock(&g_slab_mu); }
#else
static SRWLOCK g_slab_mu = SRWLOCK_INIT;
static inline void vc_slab_lock(void) { AcquireSRWLockExclusive(&g_slab_mu); }
static inline void vc_slab_unlock(void) { ReleaseSRWLockExclusive(&g_slab_mu); }
#endif

static vc_stream_t *vc_slab_alloc_stream(size_t stream_bytes, VcSlab **out_slab, int *out_slot) {
    size_t slot_b = (stream_bytes + 63u) & ~(size_t)63u;
    vc_slab_lock();
    VcSlab *s = g_slab_head;
    while (s != NULL) {
        if (s->slot_bytes == slot_b && s->free_mask != 0u) {
            int idx = 0;
            uint64_t m = s->free_mask;
            while ((m & 1u) == 0u) { m >>= 1; idx++; }
            s->free_mask &= ~(UINT64_C(1) << idx);
            vc_slab_unlock();
            *out_slab = s;
            *out_slot = idx;
            return (vc_stream_t *)(s->mem + (size_t)idx * slot_b);
        }
        s = s->next;
    }
    vc_slab_unlock();

    VcSlab *ns = (VcSlab *)malloc(sizeof(VcSlab));
    if (!ns) return NULL;
    ns->mem = (uint8_t *)vc_py_alloc64(slot_b * VC_SLAB_SLOTS);
    if (!ns->mem) { free(ns); return NULL; }
    ns->slot_bytes = slot_b;
    ns->free_mask = (~UINT64_C(0)) ^ UINT64_C(1); /* slot 0 claimed immediately */

    vc_slab_lock();
    ns->next = g_slab_head;
    g_slab_head = ns;
    vc_slab_unlock();

    *out_slab = ns;
    *out_slot = 0;
    return (vc_stream_t *)ns->mem;
}

static void vc_slab_free_stream(VcSlab *slab, int slot) {
    if (!slab || slot < 0 || slot >= VC_SLAB_SLOTS) return;
    vc_slab_lock();
    slab->free_mask |= (UINT64_C(1) << slot);
    if (slab->free_mask == ~UINT64_C(0)) {
        VcSlab **pp = &g_slab_head;
        while (*pp && *pp != slab) pp = &(*pp)->next;
        if (*pp == slab) *pp = slab->next;
        vc_slab_unlock();
        vc_py_free64(slab->mem);
        free(slab);
        return;
    }
    vc_slab_unlock();
}

/* --- Immutable Weights type (read-only mmap or aligned buffer, initialized in tp_new) --- */

typedef struct {
    PyObject_HEAD
    vc_weights_t w;
    void *data;
    size_t size;
    int is_mmap;
    size_t stream_bytes;
} VcWeightsObject;

static void VcWeights_dealloc(VcWeightsObject *self) {
    if (self->data) {
#if !defined(_WIN32)
        if (self->is_mmap) {
            munmap(self->data, self->size);
        } else {
            vc_py_free64(self->data);
        }
#else
        vc_py_free64(self->data);
#endif
        self->data = NULL;
    }
    self->size = 0;
    self->is_mmap = 0;
    self->stream_bytes = 0;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *VcWeights_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"path", NULL};
    PyObject *path_arg = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O", kwlist, &path_arg)) return NULL;

    void *buf = NULL;
    size_t fsize = 0;
    int is_mmap = 0;

#if !defined(_WIN32)
    PyObject *fs_bytes = NULL;
    if (!PyUnicode_FSConverter(path_arg, &fs_bytes)) return NULL;
    const char *cpath = PyBytes_AS_STRING(fs_bytes);
    int fd = open(cpath, O_RDONLY);
    Py_DECREF(fs_bytes);
    if (fd < 0) {
        PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, path_arg);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        PyErr_SetString(PyExc_ValueError, "Empty or unreadable .vcbin weights file");
        return NULL;
    }
    fsize = (size_t)st.st_size;
    void *mm = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) {
        PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, path_arg);
        return NULL;
    }
    buf = mm;
    is_mmap = 1;
#else
    PyObject *uni_path = NULL;
    if (!PyUnicode_FSDecoder(path_arg, &uni_path)) return NULL;
    wchar_t *wpath = PyUnicode_AsWideCharString(uni_path, NULL);
    Py_DECREF(uni_path);
    if (!wpath) return NULL;
    FILE *fp = _wfopen(wpath, L"rb");
    PyMem_Free(wpath);
    if (!fp) {
        PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, path_arg);
        return NULL;
    }
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        PyErr_SetString(PyExc_OSError, "Failed to seek .vcbin weights file");
        return NULL;
    }
    long long fsz = _ftelli64(fp);
    _fseeki64(fp, 0, SEEK_SET);
    if (fsz <= 0) {
        fclose(fp);
        PyErr_SetString(PyExc_ValueError, "Empty .vcbin weights file");
        return NULL;
    }
    fsize = (size_t)fsz;
    buf = vc_py_alloc64(fsize);
    if (!buf || fread(buf, 1, fsize, fp) != fsize) {
        vc_py_free64(buf);
        fclose(fp);
        PyErr_SetString(PyExc_OSError, "Failed to read .vcbin weights file");
        return NULL;
    }
    fclose(fp);
#endif

    VcWeightsObject *self = (VcWeightsObject *)type->tp_alloc(type, 0);
    if (!self) {
#if !defined(_WIN32)
        if (is_mmap) munmap(buf, fsize);
        else vc_py_free64(buf);
#else
        vc_py_free64(buf);
#endif
        return NULL;
    }

    int rc = vc_weights_init(&self->w, buf, fsize);
    if (rc != 0) {
#if !defined(_WIN32)
        if (is_mmap) munmap(buf, fsize);
        else vc_py_free64(buf);
#else
        vc_py_free64(buf);
#endif
        Py_DECREF(self);
        PyErr_Format(PyExc_ValueError, "vc_weights_init failed with code %d", rc);
        return NULL;
    }

    self->data = buf;
    self->size = fsize;
    self->is_mmap = is_mmap;
    self->stream_bytes = vc_stream_size(&self->w);
    return (PyObject *)self;
}

static PyObject *VcWeights_get_stream_bytes(VcWeightsObject *self, void *closure) {
    (void)closure;
    return PyLong_FromSize_t(self->stream_bytes);
}

static PyObject *VcWeights_get_dtype(VcWeightsObject *self, void *closure) {
    (void)closure;
    return PyLong_FromUnsignedLong(self->w.dtype);
}

static PyObject *VcWeights_get_nbytes(VcWeightsObject *self, void *closure) {
    (void)closure;
    return PyLong_FromSize_t(self->size);
}

static PyGetSetDef VcWeights_getset[] = {
    {"stream_bytes", (getter)VcWeights_get_stream_bytes, NULL, "Per-call stream state bytes", NULL},
    {"dtype", (getter)VcWeights_get_dtype, NULL, "Weight dtype code (1=Q8_0, 2=FP16, 3=Q4_0)", NULL},
    {"nbytes", (getter)VcWeights_get_nbytes, NULL, "Mapped .vcbin size in bytes", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject VcWeightsType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "vocal_cues._native.Weights",
    .tp_basicsize = sizeof(VcWeightsObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Immutable thread-safe read-only mmap view of .vcbin v3/v4 vocal-cues weights.",
    .tp_dealloc = (destructor)VcWeights_dealloc,
    .tp_new = VcWeights_new,
    .tp_getset = VcWeights_getset,
};

/* --- Buffer parsing helper (zero-numpy: accepts bytes/memoryview int16 or float32/float64 buffers) --- */

enum {
    VC_FMT_F32 = 0,
    VC_FMT_I16 = 1,
    VC_FMT_F64 = 2,
};

static int parse_pcm_buffer(
    PyObject *obj, Py_buffer *view, int *fmt_kind, Py_ssize_t *n_samples
) {
    if (PyObject_GetBuffer(obj, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {
        PyErr_Clear();
        if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) != 0) return -1;
    }
    const char *fmt = view->format;
    if (fmt == NULL || strcmp(fmt, "B") == 0 || strcmp(fmt, "b") == 0 || strcmp(fmt, "c") == 0) {
        if (view->len % 2 != 0) {
            PyBuffer_Release(view);
            PyErr_SetString(PyExc_ValueError, "Raw PCM16 bytes length must be a multiple of 2");
            return -1;
        }
        *fmt_kind = VC_FMT_I16;
        *n_samples = view->len / 2;
        return 0;
    }
    if (fmt[0] == '<' || fmt[0] == '=' || fmt[0] == '@') fmt++;
    if (strcmp(fmt, "f") == 0) {
        if (view->itemsize != 4) {
            PyBuffer_Release(view);
            PyErr_SetString(PyExc_ValueError, "Expected 32-bit float buffer");
            return -1;
        }
        *fmt_kind = VC_FMT_F32;
        *n_samples = view->len / 4;
        return 0;
    }
    if (strcmp(fmt, "h") == 0) {
        if (view->itemsize != 2) {
            PyBuffer_Release(view);
            PyErr_SetString(PyExc_ValueError, "Expected 16-bit int buffer");
            return -1;
        }
        *fmt_kind = VC_FMT_I16;
        *n_samples = view->len / 2;
        return 0;
    }
    if (strcmp(fmt, "d") == 0) {
        if (view->itemsize != 8) {
            PyBuffer_Release(view);
            PyErr_SetString(PyExc_ValueError, "Expected 64-bit float buffer");
            return -1;
        }
        *fmt_kind = VC_FMT_F64;
        *n_samples = view->len / 8;
        return 0;
    }
    PyBuffer_Release(view);
    PyErr_Format(
        PyExc_TypeError,
        "Unsupported PCM buffer format '%s' (expected float32, float64, int16, or PCM16 bytes)",
        view->format ? view->format : "?"
    );
    return -1;
}

static inline void pcm_slice_to_f32(const void *base, int fmt_kind, Py_ssize_t offset, float *dst, Py_ssize_t n) {
    if (fmt_kind == VC_FMT_I16) {
        const uint8_t *p = (const uint8_t *)base + offset * 2;
        const float sc = 1.0f / 32768.0f;
        for (Py_ssize_t i = 0; i < n; i++) {
            int16_t s = (int16_t)((uint16_t)p[2 * i] | ((uint16_t)p[2 * i + 1] << 8));
            dst[i] = (float)s * sc;
        }
    } else if (fmt_kind == VC_FMT_F64) {
        const uint8_t *p = (const uint8_t *)base + offset * 8;
        for (Py_ssize_t i = 0; i < n; i++) {
            double v;
            memcpy(&v, p + i * 8, sizeof(double));
            dst[i] = (float)v;
        }
    } else {
        memcpy(dst, (const uint8_t *)base + offset * 4, (size_t)n * sizeof(float));
    }
}

static inline const float *pcm_chunk_ptr(
    const void *base, int fmt_kind, Py_ssize_t offset, float *scratch, Py_ssize_t n
) {
    if (fmt_kind == VC_FMT_F32) {
        const uint8_t *p = (const uint8_t *)base + offset * 4;
        if (((uintptr_t)p & 3u) == 0u) return (const float *)p;
    }
    pcm_slice_to_f32(base, fmt_kind, offset, scratch, n);
    return scratch;
}

static PyObject *tuple_from_f32(const float *vals, int n) {
    PyObject *t = PyTuple_New(n);
    if (!t) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject *f = PyFloat_FromDouble((double)vals[i]);
        if (!f) { Py_DECREF(t); return NULL; }
        PyTuple_SET_ITEM(t, i, f);
    }
    return t;
}

static PyObject *gate_result_to_tuple(const vc_gate_result_t *r) {
    PyObject *cues = tuple_from_f32(r->cue_probs, VC_N_CLASSES);
    if (!cues) return NULL;
    PyObject *eff = tuple_from_f32(r->effective_probs, VC_N_CLASSES);
    if (!eff) { Py_DECREF(cues); return NULL; }
    PyObject *sc = PyLong_FromLong((long)r->suppressing_class);
    PyObject *sprob = PyFloat_FromDouble((double)r->suppressing_prob);
    PyObject *sp = PyFloat_FromDouble((double)r->speech_prob);
    PyObject *out = (sc && sprob && sp) ? PyTuple_New(6) : NULL;
    if (!out) {
        Py_XDECREF(sc); Py_XDECREF(sprob); Py_XDECREF(sp);
        Py_DECREF(cues); Py_DECREF(eff);
        return NULL;
    }
    PyObject *allow = r->allow_barge_in ? Py_True : Py_False;
    Py_INCREF(allow);
    PyTuple_SET_ITEM(out, 0, allow);
    PyTuple_SET_ITEM(out, 1, sc);
    PyTuple_SET_ITEM(out, 2, sprob);
    PyTuple_SET_ITEM(out, 3, sp);
    PyTuple_SET_ITEM(out, 4, cues);
    PyTuple_SET_ITEM(out, 5, eff);
    return out;
}

/* --- Stream type (compact per-call state, GIL-released inference) --- */

typedef struct {
    PyObject_HEAD
    VcWeightsObject *weights;
    vc_stream_t *stream;
    VcSlab *slab;
    float *carry;
    int slab_slot;
    int carry_len;
    int busy;
} VcStreamObject;

static float *vc_ensure_carry(VcStreamObject *self) {
    if (!self->carry) {
        self->carry = (float *)malloc(VC_CHUNK_SAMPLES * sizeof(float));
        if (!self->carry) PyErr_NoMemory();
    }
    return self->carry;
}

static void VcStream_clear_fields(VcStreamObject *self) {
    if (self->stream) {
        vc_slab_free_stream(self->slab, self->slab_slot);
        self->stream = NULL;
        self->slab = NULL;
        self->slab_slot = -1;
    }
    if (self->carry) {
        free(self->carry);
        self->carry = NULL;
    }
    Py_CLEAR(self->weights);
    self->carry_len = 0;
    self->busy = 0;
}

static void VcStream_dealloc(VcStreamObject *self) {
    VcStream_clear_fields(self);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *dict_get_owned(PyObject *d, const char *key) {
    PyObject *v = PyDict_GetItemString(d, key);
    Py_XINCREF(v);
    return v;
}

static int apply_gate_config_dict(PyObject *d, vc_gate_config_t *cfg) {
    if (!PyDict_Check(d)) {
        PyErr_SetString(PyExc_TypeError, "gate_config must be a dict or None");
        return -1;
    }
    PyObject *v;
    if ((v = dict_get_owned(d, "vad_threshold")) != NULL) {
        if (v != Py_None) cfg->vad_threshold = (float)PyFloat_AsDouble(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    if ((v = dict_get_owned(d, "speech_confirm_threshold")) != NULL) {
        cfg->speech_confirm_threshold = (v == Py_None) ? -1.0f : (float)PyFloat_AsDouble(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    if ((v = dict_get_owned(d, "speech_override_threshold")) != NULL) {
        cfg->speech_override_threshold = (v == Py_None) ? -1.0f : (float)PyFloat_AsDouble(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    if ((v = dict_get_owned(d, "suppress_mask")) != NULL) {
        if (v != Py_None) cfg->suppress_mask = (uint32_t)PyLong_AsUnsignedLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    if ((v = dict_get_owned(d, "speech_override_mask")) != NULL) {
        if (v != Py_None) cfg->speech_override_mask = (uint32_t)PyLong_AsUnsignedLong(v);
        Py_DECREF(v);
        if (PyErr_Occurred()) return -1;
    }
    if ((v = dict_get_owned(d, "idle_reset_frames")) != NULL) {
        if (v != Py_None) {
            long ir = PyLong_AsLong(v);
            Py_DECREF(v);
            if (PyErr_Occurred()) return -1;
            if (ir < 0) ir = 0;
            if (ir > 255) ir = 255;
            cfg->idle_reset_frames = (uint8_t)ir;
        } else {
            Py_DECREF(v);
        }
    }
    if ((v = dict_get_owned(d, "class_thresholds")) != NULL) {
        if (v != Py_None) {
            PyObject *seq = PySequence_Fast(v, "class_thresholds must be a sequence of 10 floats");
            Py_DECREF(v);
            if (!seq) return -1;
            if (PySequence_Fast_GET_SIZE(seq) != VC_N_CLASSES) {
                Py_DECREF(seq);
                PyErr_SetString(PyExc_ValueError, "class_thresholds must have length 10");
                return -1;
            }
            for (int i = 0; i < VC_N_CLASSES; i++) {
                PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
                Py_INCREF(item);
                cfg->class_thresholds[i] = (float)PyFloat_AsDouble(item);
                Py_DECREF(item);
                if (PyErr_Occurred()) { Py_DECREF(seq); return -1; }
            }
            Py_DECREF(seq);
        } else {
            Py_DECREF(v);
        }
    }
    if ((v = dict_get_owned(d, "class_hangover")) != NULL) {
        if (v != Py_None) {
            PyObject *seq = PySequence_Fast(v, "class_hangover must be a sequence of 10 ints");
            Py_DECREF(v);
            if (!seq) return -1;
            if (PySequence_Fast_GET_SIZE(seq) != VC_N_CLASSES) {
                Py_DECREF(seq);
                PyErr_SetString(PyExc_ValueError, "class_hangover must have length 10");
                return -1;
            }
            for (int i = 0; i < VC_N_CLASSES; i++) {
                PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
                Py_INCREF(item);
                long h = PyLong_AsLong(item);
                Py_DECREF(item);
                if (PyErr_Occurred()) { Py_DECREF(seq); return -1; }
                if (h < 1) h = 1;
                if (h > 6) h = 6;
                cfg->class_hangover[i] = (uint8_t)h;
            }
            Py_DECREF(seq);
        } else {
            Py_DECREF(v);
        }
    }
    return 0;
}

static int VcStream_init(VcStreamObject *self, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"weights", "idle_reset_frames", "gate_config", NULL};
    PyObject *w_obj = NULL;
    PyObject *ir_obj = Py_None;
    PyObject *cfg_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!|OO", kwlist, &VcWeightsType, &w_obj, &ir_obj, &cfg_obj)) {
        return -1;
    }

    VcWeightsObject *w = (VcWeightsObject *)w_obj;
    if (!w->data || w->stream_bytes == 0) {
        PyErr_SetString(PyExc_ValueError, "Weights object is not initialized");
        return -1;
    }

    vc_gate_config_t cfg;
    vc_gate_config_default(&cfg);
    if (cfg_obj != Py_None) {
        if (apply_gate_config_dict(cfg_obj, &cfg) != 0) return -1;
    }
    if (ir_obj != Py_None) {
        long ir = PyLong_AsLong(ir_obj);
        if (PyErr_Occurred()) return -1;
        if (ir < 0) ir = 0;
        if (ir > 255) ir = 255;
        cfg.idle_reset_frames = (uint8_t)ir;
    }

    if (self->busy) {
        PyErr_SetString(PyExc_RuntimeError, "Cannot reinitialize Stream while executing");
        return -1;
    }

    VcSlab *slab = NULL;
    int slot = -1;
    vc_stream_t *st = vc_slab_alloc_stream(w->stream_bytes, &slab, &slot);
    if (!st) {
        PyErr_NoMemory();
        return -1;
    }
    if (vc_stream_init(st, &w->w, &cfg) != 0) {
        vc_slab_free_stream(slab, slot);
        PyErr_SetString(PyExc_RuntimeError, "vc_stream_init failed");
        return -1;
    }

    VcStream_clear_fields(self);
    Py_INCREF(w);
    self->weights = w;
    self->stream = st;
    self->slab = slab;
    self->slab_slot = slot;
    self->carry_len = 0;
    self->busy = 0;
    return 0;
}

static int vc_stream_check_ready(VcStreamObject *self) {
    if (!self->stream) {
        PyErr_SetString(PyExc_RuntimeError, "Stream is not initialized");
        return -1;
    }
    if (self->busy) {
        PyErr_SetString(PyExc_RuntimeError, "Stream is already executing in another thread");
        return -1;
    }
    return 0;
}

static PyObject *VcStream_reset(VcStreamObject *self, PyObject *Py_UNUSED(ignored)) {
    if (vc_stream_check_ready(self) != 0) return NULL;
    vc_stream_reset(self->stream);
    self->carry_len = 0;
    Py_RETURN_NONE;
}

static PyObject *VcStream_set_idle_reset(VcStreamObject *self, PyObject *arg) {
    long frames = PyLong_AsLong(arg);
    if (PyErr_Occurred()) return NULL;
    if (vc_stream_check_ready(self) != 0) return NULL;
    vc_stream_set_idle_reset(self->stream, (int)frames);
    Py_RETURN_NONE;
}

static PyObject *VcStream_step_pcm(VcStreamObject *self, PyObject *arg) {
    Py_buffer view;
    int fmt_kind = VC_FMT_F32;
    Py_ssize_t n_samples = 0;
    if (parse_pcm_buffer(arg, &view, &fmt_kind, &n_samples) != 0) return NULL;
    if (n_samples != VC_CHUNK_SAMPLES) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "Expected %d samples, got %zd", VC_CHUNK_SAMPLES, n_samples);
        return NULL;
    }
    if (vc_stream_check_ready(self) != 0) {
        PyBuffer_Release(&view);
        return NULL;
    }
    float tmp[VC_CHUNK_SAMPLES];
    const float *pcm_ptr = pcm_chunk_ptr(view.buf, fmt_kind, 0, tmp, VC_CHUNK_SAMPLES);
    float cues[VC_N_CLASSES];
    float sp = 0.0f;
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    vc_stream_step_pcm(self->stream, pcm_ptr, cues, &sp);
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyBuffer_Release(&view);

    PyObject *ct = tuple_from_f32(cues, VC_N_CLASSES);
    PyObject *spf = ct ? PyFloat_FromDouble((double)sp) : NULL;
    PyObject *out = spf ? PyTuple_New(2) : NULL;
    if (!out) { Py_XDECREF(ct); Py_XDECREF(spf); return NULL; }
    PyTuple_SET_ITEM(out, 0, ct);
    PyTuple_SET_ITEM(out, 1, spf);
    return out;
}

static PyObject *VcStream_step_mel(VcStreamObject *self, PyObject *arg) {
    Py_buffer view;
    int fmt_kind = VC_FMT_F32;
    Py_ssize_t n_vals = 0;
    if (parse_pcm_buffer(arg, &view, &fmt_kind, &n_vals) != 0) return NULL;
    if (fmt_kind == VC_FMT_I16 || n_vals != 160) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "Expected 160 float mel values, got %zd", n_vals);
        return NULL;
    }
    if (vc_stream_check_ready(self) != 0) {
        PyBuffer_Release(&view);
        return NULL;
    }
    float tmp[160];
    const float *mel_ptr = pcm_chunk_ptr(view.buf, fmt_kind, 0, tmp, 160);
    float cues[VC_N_CLASSES];
    float sp = 0.0f;
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    vc_stream_step_mel(self->stream, mel_ptr, cues, &sp);
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyBuffer_Release(&view);

    PyObject *ct = tuple_from_f32(cues, VC_N_CLASSES);
    PyObject *spf = ct ? PyFloat_FromDouble((double)sp) : NULL;
    PyObject *out = spf ? PyTuple_New(2) : NULL;
    if (!out) { Py_XDECREF(ct); Py_XDECREF(spf); return NULL; }
    PyTuple_SET_ITEM(out, 0, ct);
    PyTuple_SET_ITEM(out, 1, spf);
    return out;
}

static PyObject *VcStream_step_gate(VcStreamObject *self, PyObject *args) {
    PyObject *buf_obj = NULL;
    float vad_prob = 1.0f;
    if (!PyArg_ParseTuple(args, "Of", &buf_obj, &vad_prob)) return NULL;

    Py_buffer view;
    int fmt_kind = VC_FMT_F32;
    Py_ssize_t n_samples = 0;
    if (parse_pcm_buffer(buf_obj, &view, &fmt_kind, &n_samples) != 0) return NULL;
    if (n_samples != VC_CHUNK_SAMPLES) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "Expected %d samples, got %zd", VC_CHUNK_SAMPLES, n_samples);
        return NULL;
    }
    if (vc_stream_check_ready(self) != 0) {
        PyBuffer_Release(&view);
        return NULL;
    }
    float tmp[VC_CHUNK_SAMPLES];
    const float *pcm_ptr = pcm_chunk_ptr(view.buf, fmt_kind, 0, tmp, VC_CHUNK_SAMPLES);
    vc_gate_result_t res;
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    vc_stream_step_gate(self->stream, pcm_ptr, vad_prob, &res);
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyBuffer_Release(&view);
    return gate_result_to_tuple(&res);
}

static PyObject *VcStream_push_pcm(VcStreamObject *self, PyObject *arg) {
    Py_buffer view;
    int fmt_kind = VC_FMT_F32;
    Py_ssize_t n_samples = 0;
    if (parse_pcm_buffer(arg, &view, &fmt_kind, &n_samples) != 0) return NULL;
    if (vc_stream_check_ready(self) != 0) {
        PyBuffer_Release(&view);
        return NULL;
    }

    Py_ssize_t total = (Py_ssize_t)self->carry_len + n_samples;
    Py_ssize_t n_chunks = total / VC_CHUNK_SAMPLES;
    if (n_chunks == 0) {
        if (n_samples > 0) {
            if (!vc_ensure_carry(self)) { PyBuffer_Release(&view); return NULL; }
            pcm_slice_to_f32(view.buf, fmt_kind, 0, self->carry + self->carry_len, n_samples);
            self->carry_len += (int)n_samples;
        }
        PyBuffer_Release(&view);
        return PyList_New(0);
    }

    Py_ssize_t rem_expected = total - n_chunks * VC_CHUNK_SAMPLES;
    if ((self->carry_len > 0 || rem_expected > 0) && !vc_ensure_carry(self)) {
        PyBuffer_Release(&view);
        return NULL;
    }

    float *cues_out = (float *)malloc((size_t)n_chunks * VC_N_CLASSES * sizeof(float));
    float *sp_out = (float *)malloc((size_t)n_chunks * sizeof(float));
    if (!cues_out || !sp_out) {
        free(cues_out); free(sp_out);
        PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }

    const void *src = view.buf;
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t pos = 0;
    float tmp[VC_CHUNK_SAMPLES];
    for (Py_ssize_t ci = 0; ci < n_chunks; ci++) {
        const float *chunk_ptr;
        if (self->carry_len > 0) {
            int need = VC_CHUNK_SAMPLES - self->carry_len;
            pcm_slice_to_f32(src, fmt_kind, pos, self->carry + self->carry_len, need);
            pos += need;
            self->carry_len = 0;
            chunk_ptr = self->carry;
        } else {
            chunk_ptr = pcm_chunk_ptr(src, fmt_kind, pos, tmp, VC_CHUNK_SAMPLES);
            pos += VC_CHUNK_SAMPLES;
        }
        vc_stream_step_pcm(self->stream, chunk_ptr, cues_out + ci * VC_N_CLASSES, sp_out + ci);
    }
    Py_ssize_t rem = n_samples - pos;
    if (rem > 0) {
        pcm_slice_to_f32(src, fmt_kind, pos, self->carry, rem);
        self->carry_len = (int)rem;
    }
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyBuffer_Release(&view);

    PyObject *list = PyList_New(n_chunks);
    if (!list) { free(cues_out); free(sp_out); return NULL; }
    for (Py_ssize_t ci = 0; ci < n_chunks; ci++) {
        PyObject *ct = tuple_from_f32(cues_out + ci * VC_N_CLASSES, VC_N_CLASSES);
        PyObject *spf = ct ? PyFloat_FromDouble((double)sp_out[ci]) : NULL;
        PyObject *pair = spf ? PyTuple_New(2) : NULL;
        if (!pair) { Py_XDECREF(ct); Py_XDECREF(spf); Py_DECREF(list); free(cues_out); free(sp_out); return NULL; }
        PyTuple_SET_ITEM(pair, 0, ct);
        PyTuple_SET_ITEM(pair, 1, spf);
        PyList_SET_ITEM(list, ci, pair);
    }
    free(cues_out);
    free(sp_out);
    return list;
}

static PyObject *VcStream_push_gate(VcStreamObject *self, PyObject *args) {
    PyObject *buf_obj = NULL;
    float vad_prob = 1.0f;
    if (!PyArg_ParseTuple(args, "Of", &buf_obj, &vad_prob)) return NULL;

    Py_buffer view;
    int fmt_kind = VC_FMT_F32;
    Py_ssize_t n_samples = 0;
    if (parse_pcm_buffer(buf_obj, &view, &fmt_kind, &n_samples) != 0) return NULL;
    if (vc_stream_check_ready(self) != 0) {
        PyBuffer_Release(&view);
        return NULL;
    }

    Py_ssize_t total = (Py_ssize_t)self->carry_len + n_samples;
    Py_ssize_t n_chunks = total / VC_CHUNK_SAMPLES;
    if (n_chunks == 0) {
        if (n_samples > 0) {
            if (!vc_ensure_carry(self)) { PyBuffer_Release(&view); return NULL; }
            pcm_slice_to_f32(view.buf, fmt_kind, 0, self->carry + self->carry_len, n_samples);
            self->carry_len += (int)n_samples;
        }
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }

    Py_ssize_t rem_expected = total - n_chunks * VC_CHUNK_SAMPLES;
    if ((self->carry_len > 0 || rem_expected > 0) && !vc_ensure_carry(self)) {
        PyBuffer_Release(&view);
        return NULL;
    }

    vc_gate_result_t last_res;
    memset(&last_res, 0, sizeof(last_res));
    const void *src = view.buf;
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t pos = 0;
    float tmp[VC_CHUNK_SAMPLES];
    for (Py_ssize_t ci = 0; ci < n_chunks; ci++) {
        const float *chunk_ptr;
        if (self->carry_len > 0) {
            int need = VC_CHUNK_SAMPLES - self->carry_len;
            pcm_slice_to_f32(src, fmt_kind, pos, self->carry + self->carry_len, need);
            pos += need;
            self->carry_len = 0;
            chunk_ptr = self->carry;
        } else {
            chunk_ptr = pcm_chunk_ptr(src, fmt_kind, pos, tmp, VC_CHUNK_SAMPLES);
            pos += VC_CHUNK_SAMPLES;
        }
        vc_stream_step_gate(self->stream, chunk_ptr, vad_prob, &last_res);
    }
    Py_ssize_t rem = n_samples - pos;
    if (rem > 0) {
        pcm_slice_to_f32(src, fmt_kind, pos, self->carry, rem);
        self->carry_len = (int)rem;
    }
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyBuffer_Release(&view);
    return gate_result_to_tuple(&last_res);
}

static PyObject *VcStream_flush(VcStreamObject *self, PyObject *Py_UNUSED(ignored)) {
    if (vc_stream_check_ready(self) != 0) return NULL;
    float cues2[2 * VC_N_CLASSES];
    float sp2[2];
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    vc_stream_flush(self->stream, cues2, sp2);
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyObject *list = PyList_New(2);
    if (!list) return NULL;
    for (int i = 0; i < 2; i++) {
        PyObject *ct = tuple_from_f32(cues2 + i * VC_N_CLASSES, VC_N_CLASSES);
        PyObject *spf = ct ? PyFloat_FromDouble((double)sp2[i]) : NULL;
        PyObject *pair = spf ? PyTuple_New(2) : NULL;
        if (!pair) { Py_XDECREF(ct); Py_XDECREF(spf); Py_DECREF(list); return NULL; }
        PyTuple_SET_ITEM(pair, 0, ct);
        PyTuple_SET_ITEM(pair, 1, spf);
        PyList_SET_ITEM(list, i, pair);
    }
    return list;
}

static PyObject *VcStream_extract_mel(VcStreamObject *self, PyObject *arg) {
    Py_buffer view;
    int fmt_kind = VC_FMT_F32;
    Py_ssize_t n_samples = 0;
    if (parse_pcm_buffer(arg, &view, &fmt_kind, &n_samples) != 0) return NULL;
    if (n_samples != VC_CHUNK_SAMPLES) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "Expected %d samples, got %zd", VC_CHUNK_SAMPLES, n_samples);
        return NULL;
    }
    if (vc_stream_check_ready(self) != 0) {
        PyBuffer_Release(&view);
        return NULL;
    }
    float tmp[VC_CHUNK_SAMPLES];
    const float *pcm_ptr = pcm_chunk_ptr(view.buf, fmt_kind, 0, tmp, VC_CHUNK_SAMPLES);
    float mel[160];
    self->busy = 1;
    Py_BEGIN_ALLOW_THREADS
    vc_stream_extract_mel(self->stream, pcm_ptr, mel);
    Py_END_ALLOW_THREADS
    self->busy = 0;
    PyBuffer_Release(&view);
    return tuple_from_f32(mel, 160);
}

static PyObject *VcStream_get_stream_bytes(VcStreamObject *self, void *closure) {
    (void)closure;
    return PyLong_FromSize_t(self->weights ? self->weights->stream_bytes : 0);
}

static PyMethodDef VcStream_methods[] = {
    {"reset", (PyCFunction)VcStream_reset, METH_NOARGS, "Reset all per-call state."},
    {"set_idle_reset", (PyCFunction)VcStream_set_idle_reset, METH_O, "Set idle reset threshold in 20 ms frames."},
    {"step_pcm", (PyCFunction)VcStream_step_pcm, METH_O, "Step one 320-sample (float32/float64/int16/bytes) chunk."},
    {"step_mel", (PyCFunction)VcStream_step_mel, METH_O, "Step one precomputed 2x80 float32 Log-Mel chunk."},
    {"step_gate", (PyCFunction)VcStream_step_gate, METH_VARARGS, "Step one 320-sample chunk + barge-in gate."},
    {"push_pcm", (PyCFunction)VcStream_push_pcm, METH_O, "Push arbitrary-length PCM buffer -> list of (cues, sp)."},
    {"push_gate", (PyCFunction)VcStream_push_gate, METH_VARARGS, "Push arbitrary-length PCM buffer + vad_prob -> last gate tuple or None."},
    {"flush", (PyCFunction)VcStream_flush, METH_NOARGS, "Flush final 2 lookahead frames."},
    {"extract_mel", (PyCFunction)VcStream_extract_mel, METH_O, "Extract 2x80 Log-Mel frame for parity testing."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef VcStream_getset[] = {
    {"stream_bytes", (getter)VcStream_get_stream_bytes, NULL, "Stream state byte size", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject VcStreamType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "vocal_cues._native.Stream",
    .tp_basicsize = sizeof(VcStreamObject),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Zero-ORT per-call streaming vocal-cues C99 kernel instance.",
    .tp_dealloc = (destructor)VcStream_dealloc,
    .tp_init = (initproc)VcStream_init,
    .tp_new = PyType_GenericNew,
    .tp_methods = VcStream_methods,
    .tp_getset = VcStream_getset,
};

static PyModuleDef native_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "vocal_cues._native",
    .m_doc = "Freestanding C99 CPython extension for vocal-cues v0.2.0 (zero onnxruntime, zero numpy).",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit__native(void) {
    if (PyType_Ready(&VcWeightsType) < 0) return NULL;
    if (PyType_Ready(&VcStreamType) < 0) return NULL;
    PyObject *m = PyModule_Create(&native_module);
    if (!m) return NULL;
    Py_INCREF(&VcWeightsType);
    if (PyModule_AddObject(m, "Weights", (PyObject *)&VcWeightsType) < 0) {
        Py_DECREF(&VcWeightsType); Py_DECREF(m); return NULL;
    }
    Py_INCREF(&VcStreamType);
    if (PyModule_AddObject(m, "Stream", (PyObject *)&VcStreamType) < 0) {
        Py_DECREF(&VcStreamType); Py_DECREF(m); return NULL;
    }
    return m;
}
