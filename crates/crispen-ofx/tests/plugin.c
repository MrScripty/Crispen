/* A small OpenFX plug-in for the tests. It multiplies by `gain`, adds `tint`,
 * moves the picture right by `shift` full-resolution pixels, and can fail.
 *
 * With KEYER defined it is another one, which gives the mean of the frames up to `reach`
 * away, multiplied by the key that is connected to its `Matte`, with that as alpha. */
#include <unistd.h>
#include <string.h>

typedef struct { void *host; const void *(*fetch)(void *, const char *, int); } Host;
typedef int (*Fn)();
typedef struct { Fn f[18]; } Suite;
typedef int Entry(const char *, const void *, void *, void *);
typedef struct {
    const char *api; int api_version; const char *id; unsigned major, minor;
    void (*set_host)(Host *); Entry *main;
} Plugin;

static Host *host;
static const Suite *props, *effects, *params, *threads, *messages;

enum { SET_POINTER, SET_STRING, SET_DOUBLE, SET_INT, SET_POINTERS, SET_STRINGS, SET_DOUBLES,
       SET_INTS, GET_POINTER, GET_STRING, GET_DOUBLE, GET_INT, GET_POINTERS, GET_STRINGS,
       GET_DOUBLES, GET_INTS };

static int set_string(void *p, const char *n, int i, const char *v) {
    return ((int (*)(void *, const char *, int, const char *))props->f[SET_STRING])(p, n, i, v);
}
static int set_double(void *p, const char *n, int i, double v) {
    return ((int (*)(void *, const char *, int, double))props->f[SET_DOUBLE])(p, n, i, v);
}
static int get_ints(void *p, const char *n, int count, int *v) {
    return ((int (*)(void *, const char *, int, int *))props->f[GET_INTS])(p, n, count, v);
}
static int get_double(void *p, const char *n, double *v) {
    return ((int (*)(void *, const char *, int, double *))props->f[GET_DOUBLE])(p, n, 0, v);
}
static void *define(void *set, const char *type, const char *name) {
    void *p = 0;
    ((int (*)(void *, const char *, const char *, void **))params->f[0])(set, type, name, &p);
    return p;
}
static void *param(void *effect, const char *name) {
    void *set = 0, *p = 0;
    ((int (*)(void *, void **))effects->f[1])(effect, &set);
    ((int (*)(void *, const char *, void **, void **))params->f[1])(set, name, &p, 0);
    return p;
}
static void *image(void *effect, const char *clip, double time) {
    void *c = 0, *i = 0;
    ((int (*)(void *, const char *, void **, void **))effects->f[3])(effect, clip, &c, 0);
    ((int (*)(void *, double, const void *, void **))effects->f[5])(c, time, 0, &i);
    return i;
}

typedef struct { const char *from; char *to; int w, h, from_row, to_row, shift; double gain, tint[3]; } Work;

static void work(unsigned index, unsigned count, void *arg) {
    Work *k = arg;
    for (int y = index; y < k->h; y += count)
        for (int x = 0; x < k->w; x++) {
            int sx = x - k->shift < 0 ? 0 : x - k->shift;
            const float *s = (const float *)(k->from + (long)y * k->from_row) + sx * 4;
            float *d = (float *)(k->to + (long)y * k->to_row) + x * 4;
            for (int c = 0; c < 3; c++) d[c] = s[c] * k->gain + k->tint[c];
            /* Mark the bottom row, to show which way up the picture is. */
            if (y == 0) d[2] = 9;
            d[3] = 1;
        }
}

#ifdef KEYER
#define ID "org.crispen.test.keyer"

static int keyer(const char *action, void *effect, void *in, void *out) {
    void *p = 0;
    double time = 0;
    int reach = 0;
    int (*get)(void *, ...) = (int (*)(void *, ...))params->f[4];
    int (*set_int)(void *, const char *, int, int) =
        (int (*)(void *, const char *, int, int))props->f[SET_INT];
    if (!strcmp(action, "OfxActionDescribe")) {
        ((int (*)(void *, void **))effects->f[0])(effect, &p);
        set_string(p, "OfxImageEffectPropSupportedContexts", 0, "OfxImageEffectContextGeneral");
        set_string(p, "OfxImageEffectPropSupportedPixelDepths", 0, "OfxBitDepthFloat");
        set_int(p, "OfxImageEffectPropTemporalClipAccess", 0, 1);
        return 0;
    }
    if (!strcmp(action, "OfxImageEffectActionDescribeInContext")) {
        const char *clips[] = {"Source", "Output", "Matte"};
        for (int i = 0; i < 3; i++) {
            ((int (*)(void *, const char *, void **))effects->f[2])(effect, clips[i], &p);
            set_string(p, "OfxImageEffectPropSupportedComponents", 0,
                       i == 2 ? "OfxImageComponentAlpha" : "OfxImageComponentRGBA");
            set_int(p, "OfxImageEffectPropTemporalClipAccess", 0, i == 0);
            set_int(p, "OfxImageClipPropIsMask", 0, i == 2);
        }
        void *set = 0;
        ((int (*)(void *, void **))effects->f[1])(effect, &set);
        define(set, "OfxParamTypeInteger", "reach");
        return 0;
    }
    if (!strcmp(action, "OfxImageEffectActionGetClipPreferences")) {
        set_string(out, "OfxImageEffectPropPreMultiplication", 0, "OfxImageAlphaPremultiplied");
        return 0;
    }
    if (!strcmp(action, "OfxImageEffectActionGetFramesNeeded")) {
        get_double(in, "OfxPropTime", &time);
        get(param(effect, "reach"), &reach);
        set_double(out, "OfxImageClipPropFrameRange_Source", 0, time - reach);
        set_double(out, "OfxImageClipPropFrameRange_Source", 1, time + reach);
        return 0;
    }
    if (strcmp(action, "OfxImageEffectActionRender")) return 14;
#ifdef SLOW
    usleep(SLOW * 1000);
#endif
    int window[4], row = 0, key_row = 0, count = 0;
    get_double(in, "OfxPropTime", &time);
    get_ints(in, "OfxImageEffectPropRenderWindow", 4, window);
    get(param(effect, "reach"), &reach);
    int (*pointer)(void *, const char *, int, void **) =
        (int (*)(void *, const char *, int, void **))props->f[GET_POINTER];
    int n = window[2] * window[3];
    float *to, *key, *from;
    void *result = image(effect, "Output", time), *matte = image(effect, "Matte", time);
    if (!result || !matte) return 1;
    pointer(result, "OfxImagePropData", 0, (void **)&to);
    pointer(matte, "OfxImagePropData", 0, (void **)&key);
    get_ints(matte, "OfxImagePropRowBytes", 1, &key_row);
    if (key_row != window[2] * 4) return 1;
    for (int d = -reach; d <= reach; d++) {
        void *source = image(effect, "Source", time + d);
        if (!source) continue; /* before the first or after the last frame */
        pointer(source, "OfxImagePropData", 0, (void **)&from);
        for (int i = 0; i < n * 4; i++) to[i] += from[i];
        count++;
        ((int (*)(void *))effects->f[6])(source);
    }
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) to[i * 4 + c] *= key[i] / count;
        to[i * 4 + 3] = key[i];
    }
    ((int (*)(void *))effects->f[6])(result);
    ((int (*)(void *))effects->f[6])(matte);
    return 0;
}
#else
#define ID "org.crispen.test.gain"
#endif

static int main_entry(const char *action, const void *handle, void *in, void *out) {
    void *effect = (void *)handle, *p = 0;
    if (!strcmp(action, "OfxActionLoad")) {
        props = host->fetch(host->host, "OfxPropertySuite", 1);
        effects = host->fetch(host->host, "OfxImageEffectSuite", 1);
        params = host->fetch(host->host, "OfxParameterSuite", 1);
        threads = host->fetch(host->host, "OfxMultiThreadSuite", 1);
        messages = host->fetch(host->host, "OfxMessageSuite", 1);
        return props && effects && params && threads && messages ? 0 : 4;
    }
#ifdef KEYER
    return keyer(action, effect, in, out);
#endif
    if (!strcmp(action, "OfxActionDescribe")) {
        ((int (*)(void *, void **))effects->f[0])(effect, &p);
        set_string(p, "OfxPropLabel", 0, "Test gain");
        set_string(p, "OfxImageEffectPluginPropGrouping", 0, "Tests");
        set_string(p, "OfxImageEffectPropSupportedContexts", 0, "OfxImageEffectContextFilter");
        set_string(p, "OfxImageEffectPropSupportedPixelDepths", 0, "OfxBitDepthFloat");
        return 0;
    }
    if (!strcmp(action, "OfxImageEffectActionDescribeInContext")) {
        const char *clips[] = {"Source", "Output"};
        for (int i = 0; i < 2; i++) {
            ((int (*)(void *, const char *, void **))effects->f[2])(effect, clips[i], &p);
            set_string(p, "OfxImageEffectPropSupportedComponents", 0, "OfxImageComponentRGBA");
        }
        void *set = 0;
        ((int (*)(void *, void **))effects->f[1])(effect, &set);
        p = define(set, "OfxParamTypeDouble", "gain");
        set_double(p, "OfxParamPropDefault", 0, 1.0);
        set_double(p, "OfxParamPropMin", 0, 0.0);
        set_double(p, "OfxParamPropMax", 0, 4.0);
        define(set, "OfxParamTypeRGB", "tint");
        define(set, "OfxParamTypeInteger", "shift");
        p = define(set, "OfxParamTypeChoice", "mode");
        set_string(p, "OfxParamPropChoiceOption", 0, "work");
        set_string(p, "OfxParamPropChoiceOption", 1, "fail");
        p = define(set, "OfxParamTypeString", "note");
        set_string(p, "OfxParamPropDefault", 0, "none");
        return 0;
    }
    if (!strcmp(action, "OfxImageEffectActionRender")) {
        double time = -1, scale = 0;
        int window[4], mode = 0, shift = 0;
        get_double(in, "OfxPropTime", &time);
        get_double(in, "OfxImageEffectPropRenderScale", &scale);
        get_ints(in, "OfxImageEffectPropRenderWindow", 4, window);
        int (*get)(void *, ...) = (int (*)(void *, ...))params->f[4];
        int (*get_at)(void *, double, ...) = (int (*)(void *, double, ...))params->f[5];
        get(param(effect, "mode"), &mode);
        if (mode == 1) {
            const char *note = 0;
            get(param(effect, "note"), &note);
            int (*say)(void *, const char *, const char *, const char *, ...) =
                (int (*)(void *, const char *, const char *, const char *, ...))messages->f[0];
            say(effect, "OfxMessageError", "", "frame %d: %s", (int)time, note);
            return 1;
        }
        Work k;
        void *from = image(effect, "Source", time), *to = image(effect, "Output", time);
        if (!from || !to || image(effect, "Source", time + 1)) return 1;
        get_at(param(effect, "gain"), time, &k.gain);
        get_at(param(effect, "tint"), time, &k.tint[0], &k.tint[1], &k.tint[2]);
        get(param(effect, "shift"), &shift);
        k.shift = shift * scale;
        k.w = window[2], k.h = window[3];
        int (*pointer)(void *, const char *, int, void **) =
            (int (*)(void *, const char *, int, void **))props->f[GET_POINTER];
        pointer(from, "OfxImagePropData", 0, (void **)&k.from);
        pointer(to, "OfxImagePropData", 0, (void **)&k.to);
        get_ints(from, "OfxImagePropRowBytes", 1, &k.from_row);
        get_ints(to, "OfxImagePropRowBytes", 1, &k.to_row);
        ((int (*)(void (*)(unsigned, unsigned, void *), unsigned, void *))threads->f[0])(work, 0, &k);
        ((int (*)(void *))effects->f[6])(from);
        ((int (*)(void *))effects->f[6])(to);
        return 0;
    }
    (void)out;
    return 14;
}

static void set_host(Host *h) { host = h; }

static Plugin plugin = {"OfxImageEffectPluginAPI", 1, ID, 1, 0, set_host, main_entry};

int OfxGetNumberOfPlugins(void) { return 1; }
Plugin *OfxGetPlugin(int i) { return i == 0 ? &plugin : 0; }
