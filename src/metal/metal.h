#pragma once

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <SDL3/SDL_metal.h>

namespace rw {
namespace metal {

struct Vertex {
	float x, y, z, w;
	uint8_t r, g, b, a;
	float u, v;
};

class Renderer {
	SDL_MetalView view = nullptr;
	CAMetalLayer *layer = nil;
	id<MTLCommandQueue> queue = nil;
	id<MTLRenderPipelineState> pipeline = nil;
	id<MTLTexture> white = nil;
	id<CAMetalDrawable> drawable = nil;
	id<MTLCommandBuffer> commands = nil;
	id<MTLRenderCommandEncoder> encoder = nil;
public:
	Renderer() = default;
	Renderer(const Renderer&) = delete;
	Renderer& operator=(const Renderer&) = delete;
	~Renderer();
	id<MTLDevice> device() const { return queue.device; }
	bool init(SDL_Window *window);
	bool begin(id<MTLTexture> target, MTLClearColor clear);
	bool draw(const Vertex *vertices, size_t count, const uint16_t *indices,
	          size_t indexCount, id<MTLTexture> texture);
	bool end(bool wait);
};

}
}
