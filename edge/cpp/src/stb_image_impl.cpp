// The single translation unit that compiles stb_image (vendor/stb_image.h, v2.34, MIT or public
// domain; see NOTICE). Only the PNG and JPEG decoders are built, to keep the parser surface
// small.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_FAILURE_USERMSG
#include "stb_image.h"
