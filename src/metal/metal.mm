#include "metal.h"

namespace rw {
namespace metal {

static_assert(sizeof(Vertex) == 28, "unexpected Metal vertex layout");

static NSString *const shader = @R"msl(
#include <metal_stdlib>
using namespace metal;
struct Vertex {
	packed_float4 position;
	uchar4 color;
	packed_float2 uv;
};
struct Output {
	float4 position [[position]];
	float4 color;
	float2 uv;
};
vertex Output transform(uint i [[vertex_id]], const device Vertex *v [[buffer(0)]],
                        constant float2 &scale [[buffer(1)]]) {
	float4 p = v[i].position;
	p.xy = p.xy * scale + float2(-1, 1);
	return {float4(p.xyz * p.w, p.w), float4(v[i].color) / 255.0, v[i].uv};
}
fragment float4 shade(Output v [[stage_in]], texture2d<float> image [[texture(0)]]) {
	constexpr sampler s(filter::nearest, address::clamp_to_edge);
	return image.sample(s, v.uv) * v.color;
}
)msl";

Renderer::~Renderer()
{
	if(encoder)
		[encoder endEncoding];
	drawable = nil;
	if(view)
		SDL_Metal_DestroyView(view);
}

bool Renderer::init(SDL_Window *window)
{
	if(queue)
		return false;
	id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
	if(!gpu)
		return false;
	NSError *error = nil;
	id<MTLLibrary> library = [gpu newLibraryWithSource:shader options:nil error:&error];
	if(!library){
		NSLog(@"Metal shader: %@", error);
		return false;
	}
	MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction = [library newFunctionWithName:@"transform"];
	desc.fragmentFunction = [library newFunctionWithName:@"shade"];
	MTLRenderPipelineColorAttachmentDescriptor *color = desc.colorAttachments[0];
	color.pixelFormat = MTLPixelFormatBGRA8Unorm;
	color.blendingEnabled = YES;
	color.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	color.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	pipeline = [gpu newRenderPipelineStateWithDescriptor:desc error:&error];
	if(!pipeline){
		NSLog(@"Metal pipeline: %@", error);
		return false;
	}
	MTLTextureDescriptor *pixel = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:color.pixelFormat
	                            width:1 height:1 mipmapped:NO];
	pixel.storageMode = MTLStorageModeShared;
	pixel.usage = MTLTextureUsageShaderRead;
	white = [gpu newTextureWithDescriptor:pixel];
	if(!white)
		return false;
	uint32_t rgba = 0xffffffff;
	[white replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&rgba bytesPerRow:4];
	id<MTLCommandQueue> q = [gpu newCommandQueue];
	if(!q)
		return false;
	if(window){
		view = SDL_Metal_CreateView(window);
		if(!view)
			return false;
		layer = (__bridge CAMetalLayer*)SDL_Metal_GetLayer(view);
		if(!layer){
			SDL_Metal_DestroyView(view);
			view = nullptr;
			return false;
		}
		layer.device = gpu;
		layer.pixelFormat = color.pixelFormat;
	}
	queue = q;
	return true;
}

bool Renderer::begin(id<MTLTexture> target, MTLClearColor clear)
{
	if(!queue || encoder)
		return false;
	id<CAMetalDrawable> frame = nil;
	if(!target){
		if(!layer || layer.drawableSize.width < 1 || layer.drawableSize.height < 1)
			return false;
		frame = [layer nextDrawable];
		target = frame.texture;
	}
	if(!target || target.device != device() || target.pixelFormat != MTLPixelFormatBGRA8Unorm ||
	   target.textureType != MTLTextureType2D || !(target.usage & MTLTextureUsageRenderTarget))
		return false;
	MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = target;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor = clear;
	id<MTLCommandBuffer> buffer = [queue commandBuffer];
	encoder = [buffer renderCommandEncoderWithDescriptor:pass];
	if(!encoder)
		return false;
	drawable = frame;
	commands = buffer;
	[encoder setRenderPipelineState:pipeline];
	float scale[] = {2.0f / target.width, -2.0f / target.height};
	[encoder setVertexBytes:scale length:sizeof(scale) atIndex:1];
	return true;
}

bool Renderer::draw(const Vertex *vertices, size_t count, const uint16_t *indices,
                    size_t indexCount, id<MTLTexture> texture)
{
	if(!encoder || !vertices || !indices || !count || !indexCount || indexCount % 3 ||
	   count > 65536 || indexCount > device().maxBufferLength / sizeof(*indices))
		return false;
	if(texture && (texture.device != device() || texture.textureType != MTLTextureType2D))
		return false;
	for(size_t i = 0; i < indexCount; i++)
		if(indices[i] >= count)
			return false;
	id<MTLBuffer> vb = [device() newBufferWithBytes:vertices length:count * sizeof(*vertices)
	                    options:MTLResourceStorageModeShared];
	id<MTLBuffer> ib = [device() newBufferWithBytes:indices length:indexCount * sizeof(*indices)
	                    options:MTLResourceStorageModeShared];
	if(!vb || !ib)
		return false;
	[encoder setVertexBuffer:vb offset:0 atIndex:0];
	[encoder setFragmentTexture:texture ? texture : white atIndex:0];
	[encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:indexCount
	                     indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0];
	return true;
}

bool Renderer::end(bool wait)
{
	if(!encoder)
		return false;
	[encoder endEncoding];
	encoder = nil;
	if(drawable)
		[commands presentDrawable:drawable];
	[commands commit];
	drawable = nil;
	if(wait)
		[commands waitUntilCompleted];
	bool ok = commands.status != MTLCommandBufferStatusError;
	commands = nil;
	return ok;
}

}
}
