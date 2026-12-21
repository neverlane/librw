#pragma once

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <SDL3/SDL_metal.h>
#include <simd/simd.h>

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
	struct UploadFrame {
		NSMutableArray<id<MTLBuffer>> *pages = nil;
		id<MTLCommandBuffer> fence = nil;
		size_t page = 0, offset = 0;
	} uploads[3];
	unsigned slot = 0;
	id<MTLBuffer> meshBuffer = nil;
	size_t meshOffset = 0;
	id<MTLSamplerState> samplers[2] = {};
	bool wrap = true;
	simd_float4 fog = {};
	simd_float2 fogRange = {};
	struct Bindings {
		id<MTLRenderPipelineState> pipeline = nil;
		id<MTLDepthStencilState> depth = nil;
		id<MTLTexture> image = nil, environment = nil;
		id<MTLSamplerState> sampler = nil;
		int cull = -1;
		bool defaultCoords = false;
		simd_float2 alpha = {-2, -2};
	} bound;
	MTLCullMode cull = MTLCullModeNone;
	simd_float2 alpha = {-1.f, 2.f};
	MTLRenderPipelineDescriptor *descriptors[2] = {};
	NSMutableDictionary<NSNumber*, id<MTLRenderPipelineState>> *variants = nil;
	MTLBlendFactor src = MTLBlendFactorSourceAlpha, dst = MTLBlendFactorOneMinusSourceAlpha;
	id<MTLRenderPipelineState> pipeline = nil;
	id<MTLRenderPipelineState> worldPipeline = nil;
	id<MTLDepthStencilState> depthStates[4] = {};
	int depthMode = -1;
	id<MTLTexture> depth = nil;
	id<MTLTexture> white = nil;
	id<CAMetalDrawable> drawable = nil;
	MTLRenderPassDescriptor *pass = nil;
	id<MTLCommandBuffer> commands = nil;
	id<MTLRenderCommandEncoder> encoder = nil;
public:
	Renderer() = default;
	Renderer(const Renderer&) = delete;
	Renderer& operator=(const Renderer&) = delete;
	~Renderer();
	id<MTLCommandQueue> commandQueue() const { return queue; }
	id<MTLDevice> device() const { return queue.device; }
	bool init(SDL_Window *window);
	bool begin(id<MTLTexture> target, MTLClearColor clear, unsigned clearMask = 3, id<MTLTexture> zBuffer = nil);
	void finishPass();
	void setFogRange(float start, float end) { fogRange = simd_make_float2(start, end); }
	void setFog(bool enabled, uint32_t color) {
		fog = simd_make_float4((color & 255)/255.f, ((color >> 8) & 255)/255.f, ((color >> 16) & 255)/255.f, enabled ? 1.f : 0.f);
	}
	void setCull(MTLCullMode mode) { cull = mode; }
	void setAlpha(float low, float high) { alpha = simd_make_float2(low, high); }
	void setWrap(bool enabled) { wrap = enabled; }
	void setDepth(bool test, bool write) { depthMode = int(test) + 2*int(write); }
	void blend(MTLBlendFactor s, MTLBlendFactor d) { src = s; dst = d; }
	bool copyFrame(id<MTLTexture> dest, int x, int y);
	void overlay(void (*callback)(void *, void *, void *));
	bool draw(const Vertex *vertices, size_t count, const uint16_t *indices,
	          size_t indexCount, id<MTLTexture> texture, const simd_float4x4 *mvp = nullptr,
	          MTLPrimitiveType type = MTLPrimitiveTypeTriangle,
	          uint32_t tint = 0xffffffff, bool reuse = false,
	          id<MTLTexture> environment = nil, const simd_float4 *coords = nullptr, float strength = 0);
	void sync(bool enabled);
	bool end(bool wait);
};

}
}
