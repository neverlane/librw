#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <new>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"
#include "rwmetal.h"

namespace rw {
namespace metal {

extern id<MTLDevice> currentDevice();
int32 nativeRasterOffset;

struct NativeRaster {
	id<MTLTexture> texture = nil;
	int32 lockedLevel = -1;
};

// Plugin offsets are only word-aligned, but ARC references need pointer alignment.
static NativeRaster*
getNative(void *object, int32 offset)
{
	uintptr_t addr = uintptr_t(PLUGINOFFSET(void, object, offset));
	constexpr uintptr_t mask = alignof(NativeRaster)-1;
	return reinterpret_cast<NativeRaster*>((addr+mask) & ~mask);
}

static void*
createNativeRaster(void *object, int32 offset, int32)
{
	new(getNative(object, offset)) NativeRaster;
	return object;
}

static void*
destroyNativeRaster(void *object, int32 offset, int32)
{
	NativeRaster *native = getNative(object, offset);
	if(native->lockedLevel >= 0)
		rwFree(static_cast<Raster*>(object)->pixels);
	native->~NativeRaster();
	return object;
}

static void*
copyNativeRaster(void *dst, void *src, int32 offset, int32)
{
	getNative(dst, offset)->texture = getNative(src, offset)->texture;
	return dst;
}

void
registerRasterPlugin()
{
	nativeRasterOffset = Raster::registerPlugin(sizeof(NativeRaster)+alignof(NativeRaster)-1,
		ID_RASTERMETAL, createNativeRaster, destroyNativeRaster, copyNativeRaster);
}

id<MTLTexture>
textureForRaster(Raster *raster)
{
	if(!raster || raster->platform != PLATFORM_METAL || !nativeRasterOffset)
		return nil;
	return getNative(raster->parent, nativeRasterOffset)->texture;
}

static Raster*
rasterCreate(Raster *raster)
{
	bool depth = raster->type == Raster::ZBUFFER;
	bool target = raster->type == Raster::CAMERATEXTURE;
	if(!depth && !target && raster->type != Raster::CAMERA &&
	   raster->type != Raster::TEXTURE && raster->type != Raster::NORMAL)
		return nullptr;
	if(raster->width < 0 || raster->height < 0 || raster->width > INT32_MAX/4)
		return nullptr;

	int32 flags = raster->format & (Raster::MIPMAP | Raster::AUTOMIPMAP);
	int32 color = (raster->format & 0xF00) == Raster::C888 ? Raster::C888 : Raster::C8888;
	raster->format = depth ? Raster::D32 : color | flags;
	raster->depth = 32;
	raster->stride = raster->originalStride = raster->width*4;
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalPixels = nullptr;

	// The onscreen camera uses the current CAMetalDrawable, not a persistent texture.
	if(!raster->width || !raster->height || raster->type == Raster::CAMERA)
		raster->flags |= Raster::DONTALLOCATE;
	if(raster->flags & Raster::DONTALLOCATE)
		return raster;

	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:depth ? MTLPixelFormatDepth32Float : MTLPixelFormatBGRA8Unorm
		width:raster->width height:raster->height mipmapped:(raster->format & Raster::MIPMAP) != 0];
	if(depth){
		desc.storageMode = MTLStorageModePrivate;
		desc.usage = MTLTextureUsageRenderTarget;
	}else{
#if defined(__arm64__)
		desc.storageMode = MTLStorageModeShared;
#endif
		desc.usage = target ? MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget : MTLTextureUsageShaderRead;
	}
	NativeRaster *native = getNative(raster, nativeRasterOffset);
	native->texture = [currentDevice() newTextureWithDescriptor:desc];
	return native->texture ? raster : nullptr;
}

static int32
rasterNumLevels(Raster *raster)
{
	return (int32)textureForRaster(raster).mipmapLevelCount;
}

id<MTLCommandQueue> currentQueue();

static bool
blitTexture(id<MTLTexture> texture, bool generateMips)
{
	id<MTLCommandQueue> queue = currentQueue();
	id<MTLCommandBuffer> commands = [queue commandBuffer];
	id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
	if(!blit)
		return false;
	if(generateMips)
		[blit generateMipmapsForTexture:texture];
#if TARGET_OS_OSX && !defined(__arm64__)
	else
		[blit synchronizeResource:texture];
#endif
	[blit endEncoding];
	[commands commit];
	[commands waitUntilCompleted];
	return commands.status == MTLCommandBufferStatusCompleted;
}

static uint8*
rasterLock(Raster *raster, int32 level, int32 mode)
{
	id<MTLTexture> texture = textureForRaster(raster);
	if(!texture || raster->parent != raster || raster->type == Raster::ZBUFFER ||
	   level < 0 || (NSUInteger)level >= texture.mipmapLevelCount ||
	   !(mode & (Raster::LOCKREAD | Raster::LOCKWRITE)))
		return nullptr;
	NativeRaster *native = getNative(raster, nativeRasterOffset);
	if(native->lockedLevel >= 0)
		return nullptr;
	int32 width = raster->originalWidth >> level;
	int32 height = raster->originalHeight >> level;
	if(width == 0) width = 1;
	if(height == 0) height = 1;
	int32 stride = width*4;
	bool fetch = !(mode & Raster::LOCKNOFETCH);
#if TARGET_OS_OSX && !defined(__arm64__)
	if(fetch && texture.storageMode == MTLStorageModeManaged && !blitTexture(texture, false))
		return nullptr;
#endif
	uint8 *pixels = (uint8*)rwMalloc(size_t(stride)*height, MEMDUR_EVENT);
	if(!pixels)
		return nullptr;
	if(fetch)
		[texture getBytes:pixels bytesPerRow:stride fromRegion:MTLRegionMake2D(0, 0, width, height)
			mipmapLevel:level];
	native->lockedLevel = level;
	raster->width = width;
	raster->height = height;
	raster->stride = stride;
	raster->pixels = pixels;
	if(mode & Raster::LOCKREAD) raster->privateFlags |= Raster::PRIVATELOCK_READ;
	if(mode & Raster::LOCKWRITE) raster->privateFlags |= Raster::PRIVATELOCK_WRITE;
	return pixels;
}

static void
rasterUnlock(Raster *raster, int32 level)
{
	NativeRaster *native = getNative(raster, nativeRasterOffset);
	if(level < 0 || native->lockedLevel != level)
		return;
	if(raster->privateFlags & Raster::PRIVATELOCK_WRITE){
		id<MTLTexture> texture = native->texture;
		[texture replaceRegion:MTLRegionMake2D(0, 0, raster->width, raster->height)
			mipmapLevel:level withBytes:raster->pixels bytesPerRow:raster->stride];
		if(level == 0 && texture.mipmapLevelCount > 1 && (raster->format & Raster::AUTOMIPMAP))
			blitTexture(texture, true);
	}
	rwFree(raster->pixels);
	raster->pixels = raster->originalPixels;
	raster->width = raster->originalWidth;
	raster->height = raster->originalHeight;
	raster->stride = raster->originalStride;
	raster->privateFlags &= ~(Raster::PRIVATELOCK_READ | Raster::PRIVATELOCK_WRITE);
	native->lockedLevel = -1;
}

static bool32
imageFindRasterFormat(Image *image, int32 type, int32 *width, int32 *height,
                      int32 *depth, int32 *format)
{
	if(!image || image->width <= 0 || image->height <= 0)
		return 0;
	switch(image->depth){
	case 4: case 8: case 16: case 24: case 32: break;
	default: return 0;
	}
	*width = image->width;
	*height = image->height;
	*depth = 32;
	*format = type | (image->depth == 24 ? Raster::C888 : Raster::C8888);
	return 1;
}

static bool32
rasterFromImage(Raster *raster, Image *image)
{
	int32 width, height, depth, format;
	if(!imageFindRasterFormat(image, raster->type, &width, &height, &depth, &format) ||
	   !image->pixels || (image->depth <= 8 && !image->palette) ||
	   raster->width != width || raster->height != height)
		return 0;
	bool locked = raster->privateFlags & Raster::PRIVATELOCK_WRITE;
	if(!locked && !rasterLock(raster, 0, Raster::LOCKWRITE | Raster::LOCKNOFETCH))
		return 0;
	for(int32 y = 0; y < height; y++){
		uint8 *src = image->pixels + y*image->stride;
		uint8 *dst = raster->pixels + y*raster->stride;
		for(int32 x = 0; x < width; x++, src += image->bpp, dst += 4){
			uint8 rgba[4];
			switch(image->depth){
			case 4: case 8:
				conv_BGRA8888_from_RGBA8888(dst, image->palette + *src*4);
				break;
			case 16:
				conv_RGBA8888_from_ARGB1555(rgba, src);
				conv_BGRA8888_from_RGBA8888(dst, rgba);
				break;
			case 24: conv_BGRA8888_from_RGB888(dst, src); break;
			case 32: conv_BGRA8888_from_RGBA8888(dst, src); break;
			}
		}
	}
	if(!locked)
		rasterUnlock(raster, 0);
	return 1;
}

static Image*
rasterToImage(Raster *raster)
{
	bool locked = raster->privateFlags & Raster::PRIVATELOCK_READ;
	if(!locked && !rasterLock(raster, 0, Raster::LOCKREAD))
		return nullptr;
	Image *image = Image::create(raster->width, raster->height, 32);
	image->allocate();
	for(int32 y = 0; y < raster->height; y++){
		uint8 *src = raster->pixels + y*raster->stride;
		uint8 *dst = image->pixels + y*image->stride;
		for(int32 x = 0; x < raster->width; x++, src += 4, dst += 4)
			conv_RGBA8888_from_BGRA8888(dst, src);
	}
	if(!locked)
		rasterUnlock(raster, 0);
	return image;
}

void
initRasterDriver(Driver *driver)
{
	driver->rasterNativeOffset = nativeRasterOffset;
	driver->rasterCreate = rasterCreate;
	driver->rasterLock = rasterLock;
	driver->rasterUnlock = rasterUnlock;
	driver->rasterLockPalette = [](Raster*, int32) -> uint8* { return nullptr; };
	driver->rasterUnlockPalette = [](Raster*) {};
	driver->rasterNumLevels = rasterNumLevels;
	driver->imageFindRasterFormat = imageFindRasterFormat;
	driver->rasterFromImage = rasterFromImage;
	driver->rasterToImage = rasterToImage;
}

} // namespace metal
} // namespace rw
