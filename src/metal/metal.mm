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
	float3 reflection;
	float strength [[flat]];
	float4 haze;
};
vertex Output transform(uint i [[vertex_id]], const device Vertex *v [[buffer(0)]],
                        constant float2 &scale [[buffer(1)]]) {
	float4 p = v[i].position;
	p.xy = p.xy * scale + float2(-1, 1);
	return {float4(p.xyz * p.w, p.w), float4(v[i].color) / 255.0, v[i].uv, float3(0), 0, float4(0)};
}
struct Uniforms {
	float4x4 mvp;
	float4 fog;
	float2 range;
	float strength;
	uchar4 tint;
};
vertex Output transformWorld(uint i [[vertex_id]], const device Vertex *v [[buffer(0)]],
                             constant Uniforms &u [[buffer(2)]], const device float4 *coords [[buffer(4)]]) {
	float4 clip = u.mvp * float4(v[i].position);
	float haze = u.fog.w * saturate((clip.w - u.range.x) / max(u.range.y - u.range.x, 0.001f));
	float3 reflection = u.strength != 0 ? coords[i].xyz : float3(0);
	return {clip, float4(v[i].color) * float4(u.tint) / 65025.0, v[i].uv, reflection, u.strength, float4(u.fog.rgb, haze)};
}
fragment float4 shade(Output v [[stage_in]], texture2d<float> image [[texture(0)]],
                      texture2d<float> env [[texture(1)]], sampler s [[sampler(0)]], constant float2 &alpha [[buffer(0)]]) {
	float4 color = image.sample(s, v.uv) * v.color;
	if(color.a < alpha.x || color.a >= alpha.y) discard_fragment();
	if(v.strength != 0 && abs(v.reflection.z) > 0.0001f){
		constexpr sampler repeatSampler(filter::linear, address::repeat);
		float3 reflected = env.sample(repeatSampler, v.reflection.xy / v.reflection.z).rgb;
		color.rgb = v.strength < 0 ? mix(color.rgb, reflected, -v.strength) : saturate(color.rgb + reflected * v.strength);
	}
	color.rgb = mix(color.rgb, v.haze.rgb, v.haze.a);
	return color;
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
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	desc.vertexFunction = [library newFunctionWithName:@"transform"];
	desc.fragmentFunction = [library newFunctionWithName:@"shade"];
	MTLRenderPipelineColorAttachmentDescriptor *color = desc.colorAttachments[0];
	color.pixelFormat = MTLPixelFormatBGRA8Unorm;
	color.blendingEnabled = YES;
	color.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	color.sourceAlphaBlendFactor = MTLBlendFactorOne;
	color.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	pipeline = [gpu newRenderPipelineStateWithDescriptor:desc error:&error];
	if(!pipeline){
		NSLog(@"Metal pipeline: %@", error);
		return false;
	}
	variants = [NSMutableDictionary new];
	descriptors[0] = [desc copy];
	desc.vertexFunction = [library newFunctionWithName:@"transformWorld"];
	descriptors[1] = desc;
	worldPipeline = [gpu newRenderPipelineStateWithDescriptor:desc error:&error];
	if(!worldPipeline){
		NSLog(@"Metal world pipeline: %@", error);
		return false;
	}
	MTLDepthStencilDescriptor *state = [MTLDepthStencilDescriptor new];
	for(int i = 0; i < 4; i++){
		state.depthCompareFunction = i & 1 ? MTLCompareFunctionLessEqual : MTLCompareFunctionAlways;
		state.depthWriteEnabled = (i & 2) != 0;
		depthStates[i] = [gpu newDepthStencilStateWithDescriptor:state];
		if(!depthStates[i]) return false;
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
		layer.framebufferOnly = NO;
		layer.pixelFormat = color.pixelFormat;
	}
	MTLSamplerDescriptor *sampler = [MTLSamplerDescriptor new];
	sampler.minFilter = sampler.magFilter = MTLSamplerMinMagFilterLinear;
	for(int i = 0; i < 2; i++){
		sampler.sAddressMode = sampler.tAddressMode = i ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
		samplers[i] = [gpu newSamplerStateWithDescriptor:sampler];
		if(!samplers[i]) return false;
	}
	for(auto &frame : uploads) frame.pages = [NSMutableArray new];
	queue = q;
	return true;
}

bool Renderer::begin(id<MTLTexture> target, MTLClearColor clear, unsigned clearMask, id<MTLTexture> zBuffer)
{
	if(!queue || encoder)
		return false;
	id<CAMetalDrawable> frame = nil;
	if(!target){
		if(!layer || layer.drawableSize.width < 1 || layer.drawableSize.height < 1)
			return false;
		frame = drawable ? drawable : [layer nextDrawable];
		target = frame.texture;
	}
	if(!target || target.device != device() || target.pixelFormat != MTLPixelFormatBGRA8Unorm ||
	   target.textureType != MTLTextureType2D || !(target.usage & MTLTextureUsageRenderTarget))
		return false;
	if(zBuffer && (zBuffer.width != target.width || zBuffer.height != target.height || zBuffer.pixelFormat != MTLPixelFormatDepth32Float))
		zBuffer = nil;
	if(!zBuffer && (!depth || depth.width != target.width || depth.height != target.height)){
		MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
		                            width:target.width height:target.height mipmapped:NO];
		desc.usage = MTLTextureUsageRenderTarget;
		desc.storageMode = MTLStorageModePrivate;
		depth = [device() newTextureWithDescriptor:desc];
		if(!depth)
			return false;
	}
	pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.depthAttachment.texture = zBuffer ? zBuffer : depth;
	pass.depthAttachment.loadAction = clearMask & 2 ? MTLLoadActionClear : MTLLoadActionLoad;
	pass.depthAttachment.storeAction = MTLStoreActionStore;
	pass.depthAttachment.clearDepth = 1.0;
	pass.colorAttachments[0].texture = target;
	pass.colorAttachments[0].loadAction = clearMask & 1 ? MTLLoadActionClear : MTLLoadActionLoad;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor = clear;
	if(!commands){
		auto &upload = uploads[slot];
		[upload.fence waitUntilCompleted];
		upload.fence = nil;
		upload.page = upload.offset = 0;
	}
	id<MTLCommandBuffer> buffer = commands ? commands : [queue commandBuffer];
	encoder = [buffer renderCommandEncoderWithDescriptor:pass];
	if(!encoder)
		return false;
	if(frame)
		drawable = frame;
	commands = buffer;
	bound = {};
	[encoder setFrontFacingWinding:MTLWindingCounterClockwise];
	float scale[] = {2.0f / target.width, -2.0f / target.height};
	[encoder setVertexBytes:scale length:sizeof(scale) atIndex:1];
	return true;
}

bool Renderer::draw(const Vertex *vertices, size_t count, const uint16_t *indices,
                    size_t indexCount, id<MTLTexture> texture, const simd_float4x4 *mvp, MTLPrimitiveType type, uint32_t tint, bool reuse,
                    id<MTLTexture> environment, const simd_float4 *coords, float strength)
{
	if(!encoder || !vertices || (!indices && indexCount > count) || !count || !indexCount || (type == MTLPrimitiveTypeTriangle && indexCount % 3) ||
	   count > 65536 || indexCount > device().maxBufferLength / sizeof(*indices))
		return false;
	if(texture && (texture.device != device() || texture.textureType != MTLTextureType2D))
		return false;
#ifndef NDEBUG
	for(size_t i = 0; indices && i < indexCount; i++)
		if(indices[i] >= count)
			return false;
#endif
	auto &upload = uploads[slot];
	size_t vbSize = reuse ? 0 : count * sizeof(*vertices), ibSize = indices ? indexCount * sizeof(*indices) : 0;
	if(!environment || !coords) strength = 0;
	size_t coordStart = (vbSize + ibSize + 15) & ~size_t(15);
	size_t bytes = coordStart + (strength != 0 ? count * sizeof(*coords) : 0);
	if(bytes > device().maxBufferLength) return false;
	if(upload.page < upload.pages.count && upload.offset + bytes > upload.pages[upload.page].length){
		upload.page++;
		upload.offset = 0;
	}
	if(upload.page == upload.pages.count || bytes > upload.pages[upload.page].length){
		id<MTLBuffer> page = [device() newBufferWithLength:MAX(bytes, 2u << 20) options:MTLResourceStorageModeShared];
		if(!page) return false;
		upload.pages[upload.page] = page;
	}
	id<MTLBuffer> buffer = upload.pages[upload.page];
	size_t vertexOffset = upload.offset, indexOffset = vertexOffset + vbSize;
	if(!reuse){
		memcpy((char*)buffer.contents + vertexOffset, vertices, vbSize);
		meshBuffer = buffer;
		meshOffset = vertexOffset;
	}
	if(ibSize) memcpy((char*)buffer.contents + indexOffset, indices, ibSize);
	size_t coordOffset = upload.offset + coordStart;
	if(strength != 0) memcpy((char*)buffer.contents + coordOffset, coords, count * sizeof(*coords));
	upload.offset += bytes;
	id<MTLRenderPipelineState> selected = mvp ? worldPipeline : pipeline;
	if(src != MTLBlendFactorSourceAlpha || dst != MTLBlendFactorOneMinusSourceAlpha){
		NSNumber *key = @((src << 8) | (dst << 1) | (mvp != nullptr));
		selected = variants[key];
		if(!selected){
			auto desc = descriptors[mvp != nullptr];
			desc.colorAttachments[0].sourceRGBBlendFactor = src;
			desc.colorAttachments[0].destinationRGBBlendFactor = dst;
			NSError *error = nil;
			selected = [device() newRenderPipelineStateWithDescriptor:desc error:&error];
			if(!selected){
				NSLog(@"Metal blend pipeline: %@", error);
				return false;
			}
			variants[key] = selected;
		}
	}
	if(bound.pipeline != selected){
		[encoder setRenderPipelineState:selected];
		bound.pipeline = selected;
	}
	auto state = depthStates[depthMode < 0 ? (mvp ? 3 : 0) : depthMode];
	if(bound.depth != state){
		[encoder setDepthStencilState:state];
		bound.depth = state;
	}
	if(mvp){
		struct Uniforms {
			simd_float4x4 mvp;
			simd_float4 fog;
			simd_float2 range;
			float strength;
			uint32_t tint;
		} uniforms = {*mvp, fog, fogRange, strength, tint};
		static_assert(sizeof(Uniforms) == 96);
		[encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:2];
		if(strength != 0 || !bound.defaultCoords){
			[encoder setVertexBuffer:buffer offset:strength != 0 ? coordOffset : 0 atIndex:4];
			bound.defaultCoords = strength == 0;
		}
	}
	if(!reuse) [encoder setVertexBuffer:meshBuffer offset:meshOffset atIndex:0];
	auto mode = mvp ? cull : MTLCullModeNone;
	if(bound.cull != int(mode)){
		[encoder setCullMode:mode];
		bound.cull = mode;
	}
	if(!simd_all(bound.alpha == alpha)){
		[encoder setFragmentBytes:&alpha length:sizeof(alpha) atIndex:0];
		bound.alpha = alpha;
	}
	if(bound.sampler != samplers[wrap]){
		[encoder setFragmentSamplerState:samplers[wrap] atIndex:0];
		bound.sampler = samplers[wrap];
	}
	if(!texture) texture = white;
	if(!environment) environment = white;
	if(bound.image != texture){
		[encoder setFragmentTexture:texture atIndex:0];
		bound.image = texture;
	}
	if(bound.environment != environment){
		[encoder setFragmentTexture:environment atIndex:1];
		bound.environment = environment;
	}
	if(!indices)
		[encoder drawPrimitives:type vertexStart:0 vertexCount:indexCount];
	else
		[encoder drawIndexedPrimitives:type indexCount:indexCount
	                     indexType:MTLIndexTypeUInt16 indexBuffer:buffer indexBufferOffset:indexOffset];
	return true;
}

bool Renderer::copyFrame(id<MTLTexture> dest, int x, int y)
{
	id<MTLTexture> src = drawable.texture;
	if(!src || !dest || !commands || src.pixelFormat != dest.pixelFormat ||
	   x < 0 || y < 0 || x >= dest.width || y >= dest.height)
		return false;
	finishPass();
	id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
	MTLSize size = MTLSizeMake(MIN(src.width, dest.width-x), MIN(src.height, dest.height-y), 1);
	[blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
	           sourceSize:size toTexture:dest destinationSlice:0 destinationLevel:0
	           destinationOrigin:MTLOriginMake(x,y,0)];
	[blit endEncoding];
	return blit != nil;
}

void Renderer::finishPass()
{
	[encoder endEncoding];
	encoder = nil;
	pass = nil;
}

void Renderer::overlay(void (*callback)(void *, void *, void *))
{
	if(callback && encoder && drawable && pass.colorAttachments[0].texture == drawable.texture)
		callback((__bridge void*)commands, (__bridge void*)encoder, (__bridge void*)pass);
}

void Renderer::sync(bool enabled)
{
	if(layer && layer.displaySyncEnabled != enabled)
		layer.displaySyncEnabled = enabled;
}

bool Renderer::end(bool wait)
{
	if(!commands)
		return false;
	finishPass();
	if(drawable)
		[commands presentDrawable:drawable];
	[commands commit];
	uploads[slot].fence = commands;
	slot = (slot + 1) % 3;
	drawable = nil;
	if(wait)
		[commands waitUntilCompleted];
	bool ok = commands.status != MTLCommandBufferStatusError;
	commands = nil;
	return ok;
}

}
}
