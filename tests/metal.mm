#import <Metal/Metal.h>
#include "../src/metal/metal.h"
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <SDL3/SDL.h>

using rw::metal::Renderer;
using rw::metal::Vertex;

struct Pixel {
	uint8_t b, g, r, a;
};

static id<MTLTexture>
makeTexture(id<MTLDevice> device, NSUInteger width, NSUInteger height, MTLTextureUsage usage)
{
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
	    texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	    width:width height:height mipmapped:NO];
	desc.storageMode = MTLStorageModeShared;
	desc.usage = usage;
	return [device newTextureWithDescriptor:desc];
}

static bool
checkPixel(id<MTLTexture> target, NSUInteger x, NSUInteger y, Pixel expected)
{
	Pixel actual = {};
	[target getBytes:&actual bytesPerRow:sizeof(actual)
	    fromRegion:MTLRegionMake2D(x, y, 1, 1) mipmapLevel:0];
	if(actual.b == expected.b && actual.g == expected.g &&
	   actual.r == expected.r && actual.a == expected.a)
		return true;
	std::fprintf(stderr, "(%zu,%zu): expected BGRA %u,%u,%u,%u, got %u,%u,%u,%u\n",
	             size_t(x), size_t(y), expected.b, expected.g, expected.r, expected.a,
	             actual.b, actual.g, actual.r, actual.a);
	return false;
}

static bool
run(Renderer &renderer)
{
	if(!renderer.init(nullptr) || !renderer.device())
		return false;

	id<MTLTexture> target = makeTexture(renderer.device(), 64, 48, MTLTextureUsageRenderTarget);
	const Vertex colored[] = {
		{ 4,  4, 0, 1, 255, 0, 0, 255, 0, 0},
		{36,  4, 0, 1, 255, 0, 0, 255, 1, 0},
		{36, 20, 0, 1, 255, 0, 0, 255, 1, 1},
		{ 4, 20, 0, 1, 255, 0, 0, 255, 0, 1}
	};
	const uint16_t indices[] = {0, 1, 2, 0, 2, 3};
	if(!target || !renderer.begin(target, MTLClearColorMake(0, 0, 1, 1)) ||
	   !renderer.draw(colored, 4, indices, 6, nil) || !renderer.end(true))
		return false;
	if(!checkPixel(target, 28, 8, {0, 0, 255, 255}) ||
	   !checkPixel(target, 12, 16, {0, 0, 255, 255}) ||
	   !checkPixel(target, 12, 32, {255, 0, 0, 255}))
		return false;

	target = makeTexture(renderer.device(), 128, 96, MTLTextureUsageRenderTarget);
	id<MTLTexture> texture = makeTexture(renderer.device(), 2, 2, MTLTextureUsageShaderRead);
	if(!target || !texture)
		return false;
	const Pixel texels[] = {
		{0, 0, 255, 255}, {0, 255, 0, 255},
		{255, 0, 0, 255}, {0, 255, 255, 255}
	};
	[texture replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0
	    withBytes:texels bytesPerRow:2 * sizeof(Pixel)];
	const Vertex textured[] = {
		{ 72, 52, 0, 1, 255, 255, 255, 255, 0, 0},
		{114, 52, 0, 1, 255, 255, 255, 255, 1, 0},
		{114, 86, 0, 1, 255, 255, 255, 255, 1, 1},
		{ 72, 86, 0, 1, 255, 255, 255, 255, 0, 1}
	};
	if(!renderer.begin(target, MTLClearColorMake(0, 0, 0, 1)) ||
	   !renderer.draw(textured, 4, indices, 6, texture) || !renderer.end(true))
		return false;
	if(!checkPixel(target, 82, 60, texels[0]) || !checkPixel(target, 103, 60, texels[1]) ||
	   !checkPixel(target, 82, 77, texels[2]) || !checkPixel(target, 103, 77, texels[3]) ||
	   !checkPixel(target, 127, 95, {0, 0, 0, 255}))
		return false;

	Vertex quad[] = {
		{-1, -1, 0, 1, 255, 0, 0, 255, 0, 0},
		{ 1, -1, 0, 1, 255, 0, 0, 255, 1, 0},
		{ 1,  1, 0, 1, 255, 0, 0, 255, 1, 1},
		{-1,  1, 0, 1, 255, 0, 0, 255, 0, 1}
	};
	simd_float4x4 nearMatrix = matrix_identity_float4x4;
	nearMatrix.columns[0].x = 0.5f;
	nearMatrix.columns[3].x = -0.5f;
	nearMatrix.columns[3].z = 0.25f;
	if(!renderer.begin(target, MTLClearColorMake(0, 0, 0, 1)) ||
	   !renderer.draw(quad, 4, indices, 6, nil, &nearMatrix))
		return false;
	for(auto &v : quad){
		v.r = 0;
		v.g = 255;
	}
	simd_float4x4 farMatrix = matrix_identity_float4x4;
	farMatrix.columns[3].z = 0.75f;
	if(!renderer.draw(quad, 4, indices, 6, nil, &farMatrix) ||
	   !renderer.draw(textured, 4, indices, 6, texture) || !renderer.end(true) ||
	   !checkPixel(target, 32, 48, {0, 0, 255, 255}) ||
	   !checkPixel(target, 96, 48, {0, 255, 0, 255}) ||
	   !checkPixel(target, 82, 77, texels[2]))
		return false;

	return renderer.begin(target, MTLClearColorMake(1, 0, 1, 1)) && renderer.end(true) &&
	       checkPixel(target, 82, 60, {255, 0, 255, 255}) &&
	       checkPixel(target, 0, 0, {255, 0, 255, 255});
}

static bool
present(SDL_Window *window)
{
	Renderer renderer;
	if(!renderer.init(window))
		return false;
	for(int width : {320, 480, 320}){
		if(!SDL_SetWindowSize(window, width, 240) || !SDL_SyncWindow(window))
			return false;
		SDL_PumpEvents();
		@autoreleasepool {
			if(!renderer.begin(nil, MTLClearColorMake(0.1, 0.2, 0.3, 1)) || !renderer.end(true))
				return false;
		}
	}
	return true;
}

int
main(int argc, char **argv)
{
	@autoreleasepool {
		if(argc == 2 && std::strcmp(argv[1], "--window") == 0){
			if(!SDL_Init(SDL_INIT_VIDEO))
				return 1;
			SDL_Window *window = SDL_CreateWindow("Metal test", 320, 240,
			    SDL_WINDOW_METAL | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_NOT_FOCUSABLE);
			bool ok = window && present(window);
			if(window)
				SDL_DestroyWindow(window);
			SDL_Quit();
			return ok ? 0 : 1;
		}
		Renderer renderer;
		if(!run(renderer)){
			std::fprintf(stderr, "Metal offscreen smoke test failed\n");
			return 1;
		}
		return 0;
	}
}
