#include "metal.h"
#include "overlay.h"
#include "../../rw.h"
#include <SDL3/SDL.h>
#include <vector>
#include <array>

namespace rw { namespace metal {
void withAutoreleasePool(void (*run)(void *), void *context)
{
	@autoreleasepool {
		run(context);
	}
}

static Renderer *renderer;
static OverlayCallback overlay;
id<MTLTexture> textureForRaster(Raster *);
id<MTLDevice> currentDevice() { return renderer ? renderer->device() : nil; }
id<MTLCommandQueue> currentQueue() { return renderer ? renderer->commandQueue() : nil; }
void *getDevice() { return (__bridge void*)currentDevice(); }
void setOverlayCallback(OverlayCallback cb) { overlay = cb; }

static EngineOpenParams params;
static std::vector<VideoMode> modes;
static int videoMode;
static std::array<void*, GSALPHATESTREF+1> states;
static simd_float4x4 viewProjection, immediateTransform;
static std::vector<Vertex> immediate;
static Raster *active;
static MTLClearColor clearColor;
static unsigned clearMask;

static simd_float4x4 matrix(const Matrix &m)
{
	return simd_matrix(simd_make_float4(m.right.x,m.right.y,m.right.z,0),
	                   simd_make_float4(m.up.x,m.up.y,m.up.z,0),
	                   simd_make_float4(m.at.x,m.at.y,m.at.z,0),
	                   simd_make_float4(m.pos.x,m.pos.y,m.pos.z,1));
}

static void beginUpdate(Camera *cam)
{
	Matrix inv;
	Matrix::invert(&inv, cam->getFrame()->getLTM());
	auto view = matrix(inv);
	for(auto &column : view.columns)
		column.x = -column.x;
	bool perspective = cam->projection == Camera::PERSPECTIVE;
	float z = (perspective ? cam->farPlane : 1.f)/(cam->farPlane-cam->nearPlane);
	float x = 1.f/cam->viewWindow.x, y = 1.f/cam->viewWindow.y;
	float ox = cam->viewOffset.x*x, oy = cam->viewOffset.y*y;
	auto proj = simd_matrix(simd_make_float4(x,0,0,0), simd_make_float4(0,y,0,0),
	                        simd_make_float4(ox,oy,z,perspective ? 1.f : 0.f),
	                        simd_make_float4(-ox,-oy,-cam->nearPlane*z,perspective ? 0.f : 1.f));
	memcpy(&cam->devView, &view, sizeof(view));
	memcpy(&cam->devProj, &proj, sizeof(proj));
	viewProjection = simd_mul(proj, view);
	renderer->setFogRange(cam->fogPlane, cam->farPlane);
	if(active && active == cam->frameBuffer && !clearMask)
		return;
	renderer->finishPass();
	active = nullptr;
	Raster *r = cam->frameBuffer;
	if(!r) return;
	id<MTLTexture> target = textureForRaster(r);
	if(!target && r->type != Raster::CAMERA) return;
	if(renderer->begin(target, clearColor, clearMask, textureForRaster(cam->zBuffer)))
		active = r;
	clearMask = 0;
}

static void clearCamera(Camera *, RGBA *c, uint32 flags)
{
	if(c && (flags & Camera::CLEARIMAGE))
		clearColor = MTLClearColorMake(c->red/255., c->green/255., c->blue/255., c->alpha/255.);
	clearMask |= flags;
}

static void showRaster(Raster *, uint32 flags)
{
	renderer->sync((flags & Raster::FLIPWAITVSYNCH) != 0);
	renderer->overlay(overlay);
	renderer->end(false);
	active = nullptr;
}

static void setState(int32 key, void *value)
{
	if(unsigned(key) < states.size()) states[key] = value;
	if(renderer && (key == FOGENABLE || key == FOGCOLOR))
		renderer->setFog(states[FOGENABLE] != nullptr, uint32(uintptr_t(states[FOGCOLOR])));
	if(renderer && key == CULLMODE)
		renderer->setCull(uintptr_t(value) == CULLBACK ? MTLCullModeBack :
		                  uintptr_t(value) == CULLFRONT ? MTLCullModeFront : MTLCullModeNone);
	if(renderer && (key == ALPHATESTFUNC || key == ALPHATESTREF)){
		float ref = float(uintptr_t(states[ALPHATESTREF]) & 255);
		switch(uintptr_t(states[ALPHATESTFUNC])){
		case ALPHAGREATEREQUAL: renderer->setAlpha((ref - .5f)/255.f, 2.f); break;
		case ALPHALESS: renderer->setAlpha(-1.f, (ref - .5f)/255.f); break;
		case ALPHAGREATER: renderer->setAlpha((ref + .5f)/255.f, 2.f); break;
		default: renderer->setAlpha(-1.f, 2.f); break;
		}
	}
	if(renderer && key == TEXTUREADDRESS)
		renderer->setWrap(uintptr_t(value) == Texture::WRAP);
	if(renderer && (key == ZTESTENABLE || key == ZWRITEENABLE))
		renderer->setDepth(states[ZTESTENABLE], states[ZWRITEENABLE]);
	if(renderer && (key == SRCBLEND || key == DESTBLEND)){
		static constexpr MTLBlendFactor factors[] = {
			MTLBlendFactorZero, MTLBlendFactorZero, MTLBlendFactorOne,
			MTLBlendFactorSourceColor, MTLBlendFactorOneMinusSourceColor,
			MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha,
			MTLBlendFactorDestinationAlpha, MTLBlendFactorOneMinusDestinationAlpha,
			MTLBlendFactorDestinationColor, MTLBlendFactorOneMinusDestinationColor,
			MTLBlendFactorSourceAlphaSaturated
		};
		auto s = uintptr_t(states[SRCBLEND]), d = uintptr_t(states[DESTBLEND]);
		if(s && d && s <= BLENDSRCALPHASAT && d <= BLENDSRCALPHASAT)
			renderer->blend(factors[s], factors[d]);
	}
}
static void *getState(int32 key)
{
	return unsigned(key) < states.size() ? states[key] : nullptr;
}

bool drawMesh(const Vertex *v, size_t count, const uint16_t *idx, size_t n, Raster *texture, const Matrix *world, RGBA color, bool reuse, const Environment &env, const simd_float4 *coords)
{
	auto mvp = world ? simd_mul(viewProjection, matrix(*world)) : viewProjection;
	uint32 tint;
	memcpy(&tint, &color, sizeof(tint));
	return renderer->draw(v, count, idx, n, textureForRaster(texture), &mvp, MTLPrimitiveTypeTriangle, tint, reuse,
	                      textureForRaster(env.texture), coords, env.secondUV ? -env.strength : env.strength);
}

static void primitive(PrimitiveType prim, const Vertex *v, int32 count, void *indices, int32 n, const simd_float4x4 *mvp)
{
	if(!v || count <= 0 || count > 65536 || n <= 0) return;
	auto idx = static_cast<uint16*>(indices);
	static thread_local std::vector<uint16> generated;
	MTLPrimitiveType type;
	switch(prim){
	case PRIMTYPELINELIST: type = MTLPrimitiveTypeLine; break;
	case PRIMTYPEPOLYLINE: type = MTLPrimitiveTypeLineStrip; break;
	case PRIMTYPEPOINTLIST: type = MTLPrimitiveTypePoint; break;
	case PRIMTYPETRILIST: type = MTLPrimitiveTypeTriangle; break;
	case PRIMTYPETRISTRIP: type = MTLPrimitiveTypeTriangleStrip; break;
	case PRIMTYPETRIFAN:
		generated.clear();
		type = MTLPrimitiveTypeTriangle;
		for(int i = 2; i < n; i++)
			for(int j : {0, i-1, i}) generated.push_back(idx ? idx[j] : j);
		idx = generated.data();
		n = generated.size();
		break;
	default: return;
	}
	auto texture = textureForRaster(static_cast<Raster*>(states[TEXTURERASTER]));
	renderer->draw(v, count, idx, n, texture, mvp, type);
}

static void draw2D(PrimitiveType type, void *vertices, int32 count, void *indices, int32 n)
{
	static_assert(sizeof(Vertex) == sizeof(Im2DVertex));
	primitive(type, static_cast<Vertex*>(vertices), count, indices, n, nullptr);
}

static void transform(void *vertices, int32 count, Matrix *world, uint32)
{
	immediateTransform = world ? simd_mul(viewProjection, matrix(*world)) : viewProjection;
	immediate.clear();
	auto v = static_cast<Im3DVertex*>(vertices);
	for(int i = 0; i < count; i++, v++)
		immediate.push_back({v->position.x,v->position.y,v->position.z,1,v->r,v->g,v->b,v->a,v->u,v->v});
}
static void draw3D(PrimitiveType type, void *indices, int32 n)
{
	primitive(type, immediate.data(), immediate.size(), indices, n, &immediateTransform);
}

static int deviceSystem(DeviceReq req, void *arg, int32 n)
{
	switch(req){
	case DEVICEOPEN: {
		if(!arg) return 0;
		params = *static_cast<EngineOpenParams*>(arg);
		if(!params.window || !*params.window) return 0;
		videoMode = 0;
		modes = {{params.width, params.height, 32, 0}};
		int count = 0;
		auto display = SDL_GetDisplayForWindow(*params.window);
		auto list = SDL_GetFullscreenDisplayModes(display, &count);
		for(int i = 0; i < count; i++){
			if(modes.size() > 1 && modes.back().width == list[i]->w && modes.back().height == list[i]->h) continue;
			modes.push_back({list[i]->w, list[i]->h, 32, VIDEOMODEEXCLUSIVE});
		}
		SDL_free(list);
		return 1;
	}
	case DEVICEINIT:
		renderer = new Renderer;
		if(!renderer->init(*params.window)){
			delete renderer;
			renderer = nullptr;
			return 0;
		}
		NSLog(@"librw Metal: %@", currentDevice().name);
		return 1;
	case DEVICETERM:
	case DEVICECLOSE:
		delete renderer;
		renderer = nullptr;
		active = nullptr;
		clearMask = 0;
		states.fill(nullptr);
		return 1;
	case DEVICEFINALIZE:
	case DEVICEGETNUMSUBSYSTEMS:
	case DEVICEGETMAXMULTISAMPLINGLEVELS:
	case DEVICEGETMULTISAMPLINGLEVELS: return 1;
	case DEVICESETMULTISAMPLINGLEVELS: return n <= 1;
	case DEVICEGETCURRENTSUBSYSTEM: return 0;
	case DEVICEGETNUMVIDEOMODES: return modes.size();
	case DEVICEGETCURRENTVIDEOMODE: return videoMode;
	case DEVICESETSUBSYSTEM: return n == 0;
	case DEVICESETVIDEOMODE:
		if(unsigned(n) >= modes.size()) return 0;
		videoMode = n;
		return 1;
	case DEVICEGETSUBSSYSTEMINFO:
		if(n != 0 || !arg) return 0;
		*static_cast<SubSystemInfo*>(arg) = {"Metal"};
		return 1;
	case DEVICEGETVIDEOMODEINFO:
		if(unsigned(n) >= modes.size() || !arg) return 0;
		*static_cast<VideoMode*>(arg) = modes[n];
		return 1;
	default: return 0;
	}
}

Device renderdevice = {
	0, 1, beginUpdate, [](Camera*){}, clearCamera, showRaster,
	[](Raster *src, int32 x, int32 y) -> bool32 {
		if(!src || src->type != Raster::CAMERA) return 0;
		active = nullptr;
		return renderer->copyFrame(textureForRaster(Raster::getCurrentContext()), x, y);
	}, setState, getState,
	[](void *v, int32 n, int32 a, int32 b){ uint16 i[] = {uint16(a),uint16(b)}; draw2D(PRIMTYPELINELIST,v,n,i,2); },
	[](void *v, int32 n, int32 a, int32 b, int32 c){ uint16 i[] = {uint16(a),uint16(b),uint16(c)}; draw2D(PRIMTYPETRILIST,v,n,i,3); },
	[](PrimitiveType t, void *v, int32 n){ draw2D(t,v,n,nullptr,n); }, draw2D,
	transform, [](PrimitiveType t){ draw3D(t,nullptr,immediate.size()); }, draw3D,
	[](){ immediate.clear(); }, deviceSystem
};

} }
