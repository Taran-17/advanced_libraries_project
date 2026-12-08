// Minimal binary PGM (P5, 8-bit) reader/writer. No external image library needed.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace pgm {

// Reads the next integer from the header, skipping whitespace and '#' comments.
inline bool nextInt(FILE *f, int &value) {
    int c = fgetc(f);
    while (c != EOF) {
        if (c == '#') { while (c != '\n' && c != EOF) c = fgetc(f); }
        else if (c >= '0' && c <= '9') break;
        c = fgetc(f);
    }
    if (c == EOF) return false;
    value = 0;
    while (c >= '0' && c <= '9') { value = value * 10 + (c - '0'); c = fgetc(f); }
    return true;  // the single whitespace after the number is consumed
}

inline bool readHeader(FILE *f, int &w, int &h) {
    if (fgetc(f) != 'P' || fgetc(f) != '5') return false;
    int maxval = 0;
    if (!nextInt(f, w) || !nextInt(f, h) || !nextInt(f, maxval)) return false;
    return maxval == 255 && w > 0 && h > 0;
}

// Only parses the header (used for the sizing pre-scan).
inline bool query(const std::string &path, int &w, int &h) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = readHeader(f, w, h);
    fclose(f);
    return ok;
}

// Reads pixels into a caller-provided buffer (must hold w*h bytes).
inline bool read(const std::string &path, int &w, int &h, uint8_t *dst) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = readHeader(f, w, h) &&
              fread(dst, 1, (size_t)w * h, f) == (size_t)w * h;
    fclose(f);
    return ok;
}

inline bool write(const std::string &path, int w, int h, const uint8_t *src) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P5\n%d %d\n255\n", w, h);
    bool ok = fwrite(src, 1, (size_t)w * h, f) == (size_t)w * h;
    fclose(f);
    return ok;
}

}  // namespace pgm
