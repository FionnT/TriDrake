#include "picture/image.h"
#include "base/parallel.h"
#include "base/windows.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <wincodec.h>
#include <wrl/client.h>

namespace tridrake {

using Microsoft::WRL::ComPtr;

// how a camera held the picture, from its notes (EXIF); 1 = upright
static int orientation(IWICBitmapFrameDecode* frame) {
    ComPtr<IWICMetadataQueryReader> notes;
    if (FAILED(frame->GetMetadataQueryReader(&notes))) return 1;
    int found = 1;
    for (const wchar_t* where : {L"/app1/ifd/{ushort=274}", L"/ifd/{ushort=274}"}) {
        PROPVARIANT v;
        PropVariantInit(&v);
        if (SUCCEEDED(notes->GetMetadataByName(where, &v)) && v.vt == VT_UI2) found = v.uiVal;
        PropVariantClear(&v);
        if (found != 1) break;
    }
    return found;
}

static WICBitmapTransformOptions upright(int orientation) {
    switch (orientation) {
    case 2:
        return WICBitmapTransformFlipHorizontal;
    case 3:
        return WICBitmapTransformRotate180;
    case 4:
        return WICBitmapTransformFlipVertical;
    case 5:
        return WICBitmapTransformOptions(WICBitmapTransformRotate90 | WICBitmapTransformFlipHorizontal);
    case 6:
        return WICBitmapTransformRotate90;
    case 7:
        return WICBitmapTransformOptions(WICBitmapTransformRotate270 | WICBitmapTransformFlipHorizontal);
    case 8:
        return WICBitmapTransformRotate270;
    default:
        return WICBitmapTransformRotate0;
    }
}

// Of a PNG file that was cut off, Windows shows what is there and leaves the rest black. The model would describe that as the picture.
static bool cut_off(const uint8_t* file, size_t bytes) {
    static constexpr uint8_t PNG[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (bytes < 8 || memcmp(file, PNG, 8)) return false;
    // blocks of [length][name][content][checksum]; the last one is called IEND
    for (size_t at = 8; at + 12 <= bytes;) {
        const uint8_t* const b = file + at;
        if (!memcmp(b + 4, "IEND", 4)) return false;
        at += 12 + (size_t(b[0]) << 24 | size_t(b[1]) << 16 | size_t(b[2]) << 8 | b[3]);
    }
    return true;
}

std::string decode_image(const void* file, size_t bytes, Image& out) {
    constexpr double MOST_PIXELS = 1e8; // a small file can claim to be a huge picture
    const HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);

    struct Leave {
        bool yes;

        ~Leave() {
            if (yes) CoUninitialize();
        }
    } leave{SUCCEEDED(com)};

    ComPtr<IWICImagingFactory> factory;
    ComPtr<IWICStream> stream;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) ||
        FAILED(factory->CreateStream(&stream)))
        return "Windows' picture decoder is not available";
    if (!bytes || bytes > UINT32_MAX ||
        FAILED(stream->InitializeFromMemory((BYTE*) const_cast<void*>(file), (DWORD) bytes)))
        return "the picture is empty or too large";
    if (cut_off((const uint8_t*) file, bytes)) return "the picture file is incomplete";
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    if (FAILED(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)))
        return "this is not a picture that Windows can read";
    ComPtr<IWICFormatConverter> colors;
    if (FAILED(factory->CreateFormatConverter(&colors)) ||
        FAILED(colors->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0,
                                  WICBitmapPaletteTypeCustom)))
        return "the picture's colors are in a form that Windows cannot convert";
    UINT w = 0, h = 0;
    colors->GetSize(&w, &h);
    if (!w || !h || double(w) * h > MOST_PIXELS) return "the picture is larger than 100 megapixels";
    std::vector<uint8_t> rgba(size_t(w) * h * 4);
    if (FAILED(colors->CopyPixels(nullptr, w * 4, (UINT) rgba.size(), rgba.data()))) return "the picture is damaged";
    if (const auto turn = upright(orientation(frame.Get())); turn != WICBitmapTransformRotate0) {
        ComPtr<IWICBitmap> whole; // turning needs all of it at hand
        ComPtr<IWICBitmapFlipRotator> turned;
        if (FAILED(factory->CreateBitmapFromMemory(w, h, GUID_WICPixelFormat32bppRGBA, w * 4, (UINT) rgba.size(),
                                                   rgba.data(), &whole)) ||
            FAILED(factory->CreateBitmapFlipRotator(&turned)) || FAILED(turned->Initialize(whole.Get(), turn)))
            return "the picture could not be turned upright";
        std::vector<uint8_t> v(rgba.size());
        turned->GetSize(&w, &h);
        if (FAILED(turned->CopyPixels(nullptr, w * 4, (UINT) v.size(), v.data())))
            return "the picture could not be turned upright";
        rgba.swap(v);
    }
    out.w = (int) w;
    out.h = (int) h;
    out.rgb.resize(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        const int a = rgba[i * 4 + 3];
        for (int c = 0; c < 3; ++c) out.rgb[i * 3 + c] = uint8_t((rgba[i * 4 + c] * a + 255 * (255 - a) + 127) / 255);
    }
    return "";
}

void picture_size(int w, int h, int most, int& wide, int& high) {
    constexpr int LEAST = 8;
    constexpr float SIDE = PIECE_PIXELS, AREA = SIDE * SIDE;
    // to the nearest, halves to the even neighbour
    wide = std::max(1, (int) std::nearbyint(w / SIDE));
    high = std::max(1, (int) std::nearbyint(h / SIDE));
    if (wide * high > most) {
        const float f = std::sqrt(float(h) * w / (most * AREA));
        wide = std::max(1, (int) std::floor(w / f / SIDE));
        high = std::max(1, (int) std::floor(h / f / SIDE));
        if (wide * high > most) (wide > high ? wide : high) = most; // a line: one piece high or wide
    } else if (wide * high < LEAST) {
        const float f = std::sqrt(LEAST * AREA / (float(h) * w));
        wide = std::max(1, (int) std::ceil(w * f / SIDE));
        high = std::max(1, (int) std::ceil(h * f / SIDE));
    }
}

// For every new pixel along one side: where its old neighbours begin, and their weights as whole numbers.
struct Weights {
    static constexpr int BITS = 22;

    int most; // neighbours
    std::vector<int> first, count, w;

    Weights(int from, int to) {
        const double step = double(from) / to, wide = std::max(step, 1.), reach = 2 * wide;
        most = (int) std::ceil(reach) * 2 + 1;
        first.resize(to);
        count.resize(to);
        w.resize(size_t(to) * most);
        std::vector<double> v(most);
        for (int i = 0; i < to; ++i) {
            const double middle = (i + 0.5) * step;
            first[i] = std::max(0, int(middle - reach + 0.5));
            count[i] = std::min(from, int(middle + reach + 0.5)) - first[i];
            double sum = 0;
            for (int k = 0; k < count[i]; ++k) sum += v[k] = cubic((k + first[i] - middle + 0.5) * (1 / wide));
            for (int k = 0; k < count[i]; ++k) {
                const double x = (sum != 0 ? v[k] / sum : v[k]) * (1 << BITS);
                w[size_t(i) * most + k] = int(x < 0 ? x - 0.5 : x + 0.5);
            }
        }
    }

    static double cubic(double x) {
        constexpr double A = -0.5;
        x = std::fabs(x);
        if (x < 1) return ((A + 2) * x - (A + 3)) * x * x + 1;
        if (x < 2) return (((x - 5) * x + 8) * x - 4) * A;
        return 0;
    }
};

static uint8_t pixel(int sum) {
    return (uint8_t) std::clamp(sum >> Weights::BITS, 0, 255);
}

// rows [0, n) in a few pieces side by side
template <class F> static void over_rows(int n, F&& f) {
    constexpr int PIECES = 8;
    std::vector<std::function<void()>> work;
    for (int p = 0; p < PIECES; ++p)
        work.push_back([&f, a = n * p / PIECES, b = n * (p + 1) / PIECES] {
            for (int y = a; y < b; ++y) f(y);
        });
    in_parallel(work);
}

Image scaled(const Image& from, int w, int h) {
    if (from.w == w && from.h == h) return from;
    constexpr int HALF = 1 << (Weights::BITS - 1);
    Image x{w, from.h, std::vector<uint8_t>(size_t(w) * from.h * 3)}; // first along the rows, then along the columns
    if (from.w == w) {
        x = from;
    } else {
        const Weights k(from.w, w);
        over_rows(from.h, [&](int y) {
            const uint8_t* const a = &from.rgb[size_t(y) * from.w * 3];
            for (int i = 0; i < w; ++i)
                for (int c = 0; c < 3; ++c) {
                    int sum = HALF;
                    for (int j = 0; j < k.count[i]; ++j)
                        sum += a[size_t(k.first[i] + j) * 3 + c] * k.w[size_t(i) * k.most + j];
                    x.rgb[(size_t(y) * w + i) * 3 + c] = pixel(sum);
                }
        });
    }
    if (from.h == h) return x;
    const Weights k(from.h, h);
    Image out{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
    over_rows(h, [&](int y) {
        for (int i = 0; i < w * 3; ++i) {
            int sum = HALF;
            for (int j = 0; j < k.count[y]; ++j)
                sum += x.rgb[size_t(k.first[y] + j) * w * 3 + i] * k.w[size_t(y) * k.most + j];
            out.rgb[size_t(y) * w * 3 + i] = pixel(sum);
        }
    });
    return out;
}

} // namespace tridrake
