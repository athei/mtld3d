// Stands in for Steam's gameoverlayrenderer.dylib in the unit tests.
//
// overlay_commit reads a layer the way the overlay's commit hook does: only
// with extended dynamic range on, and with no check of the name for NULL. A
// layer whose getter answers with a space that has no name crashes it. The
// constructor reads the layer named in the environment, if any, so a library
// loaded late shows what the layer answers before its initializers are done.

#include <CoreGraphics/CoreGraphics.h>
#include <objc/message.h>
#include <stdlib.h>

int overlay_commit(void *layer) {
    BOOL (*extended)(void *, SEL) = (BOOL (*)(void *, SEL))objc_msgSend;
    CGColorSpaceRef (*space)(void *, SEL) = (CGColorSpaceRef (*)(void *, SEL))objc_msgSend;
    if (!extended(layer, sel_registerName("wantsExtendedDynamicRangeContent"))) {
        return -1;
    }
    CFStringRef name = CGColorSpaceCopyName(space(layer, sel_registerName("colorspace")));
    return CFStringHasSuffix(name, CFSTR("_PQ"));
}

__attribute__((constructor)) static void overlay_loaded(void) {
    const char *layer = getenv("MTLD3D_TEST_OVERLAY_LAYER");
    if (layer != NULL) {
        overlay_commit((void *)strtoull(layer, NULL, 16));
    }
}
