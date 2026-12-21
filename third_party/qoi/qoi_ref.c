/* Benchmark wrapper around phoboslab/qoi (MIT). https://github.com/phoboslab/qoi */

#define QOI_IMPLEMENTATION
#include "qoi.h"

#ifdef _WIN32
#define QOI_EXPORT __declspec(dllexport)
#else
#define QOI_EXPORT
#endif

QOI_EXPORT void *qoif_encode(
    const unsigned char *pixels,
    int width,
    int height,
    int channels,
    int colorspace,
    int *out_len)
{
    qoi_desc desc;
    desc.width = (unsigned int)width;
    desc.height = (unsigned int)height;
    desc.channels = (unsigned char)channels;
    desc.colorspace = (unsigned char)colorspace;
    return qoi_encode(pixels, &desc, out_len);
}

QOI_EXPORT void *qoif_decode(
    const unsigned char *data,
    int size,
    int *width,
    int *height,
    int *channels,
    int *colorspace)
{
    qoi_desc desc;
    void *pixels = qoi_decode(data, size, &desc, 0);
    if (!pixels) {
        *width = 0;
        *height = 0;
        *channels = 0;
        *colorspace = 0;
        return 0;
    }
    *width = (int)desc.width;
    *height = (int)desc.height;
    *channels = (int)desc.channels;
    *colorspace = (int)desc.colorspace;
    return pixels;
}

QOI_EXPORT void qoif_free(void *ptr)
{
    QOI_FREE(ptr);
}
