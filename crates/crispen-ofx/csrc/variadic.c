/* The OpenFX calls that take a variable number of arguments, which stable Rust
 * cannot define. They only move values between the caller and `suites.rs`. */
#include <stdarg.h>
#include <stdio.h>

enum { NOTHING, INTS, DOUBLES, STRING };

typedef struct {
    int kind, count;
    int i[4];
    double d[4];
    const char *s;
} Values;

int crispen_ofx_read(void *param, Values *out);
int crispen_ofx_shape(void *param, Values *out);
int crispen_ofx_write(void *param, const Values *in);
int crispen_ofx_say(void *effect, const char *type, const char *text);

/* `scale` < 0 returns values as they are; otherwise doubles are multiplied. */
static int get(void *param, double scale, va_list args) {
    Values v;
    int status = crispen_ofx_read(param, &v);
    if (status) return status;
    if (v.kind == NOTHING || (scale >= 0 && v.kind != DOUBLES)) return 5;
    for (int k = 0; k < v.count; k++) {
        if (v.kind == INTS) *va_arg(args, int *) = v.i[k];
        if (v.kind == DOUBLES) *va_arg(args, double *) = scale < 0 ? v.d[k] : v.d[k] * scale;
        if (v.kind == STRING) *va_arg(args, const char **) = v.s;
    }
    return 0;
}

static int set(void *param, va_list args) {
    Values v;
    int status = crispen_ofx_shape(param, &v);
    if (status) return status;
    if (v.kind == NOTHING) return 5;
    for (int k = 0; k < v.count; k++) {
        if (v.kind == INTS) v.i[k] = va_arg(args, int);
        if (v.kind == DOUBLES) v.d[k] = va_arg(args, double);
        if (v.kind == STRING) v.s = va_arg(args, const char *);
    }
    return crispen_ofx_write(param, &v);
}

#define FORWARD(last, call) \
    va_list args;           \
    va_start(args, last);   \
    int status = call;      \
    va_end(args);           \
    return status

int crispen_ofx_param_get(void *param, ...) { FORWARD(param, get(param, -1, args)); }
int crispen_ofx_param_get_at(void *param, double time, ...) { FORWARD(time, get(param, -1, args)); }
/* Parameters are constant while an effect runs. */
int crispen_ofx_param_derivative(void *param, double time, ...) { FORWARD(time, get(param, 0, args)); }
int crispen_ofx_param_integral(void *param, double from, double to, ...) {
    FORWARD(to, get(param, to > from ? to - from : 0, args));
}
int crispen_ofx_param_set(void *param, ...) { FORWARD(param, set(param, args)); }
int crispen_ofx_param_set_at(void *param, double time, ...) { FORWARD(time, set(param, args)); }

static int say(void *effect, const char *type, const char *format, va_list args) {
    char text[1024];
    vsnprintf(text, sizeof text, format ? format : "", args);
    return crispen_ofx_say(effect, type, text);
}

int crispen_ofx_message(void *handle, const char *type, const char *id, const char *format, ...) {
    (void)id;
    FORWARD(format, say(handle, type, format, args));
}
