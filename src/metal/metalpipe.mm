#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwanim.h"
#include "../rwplugins.h"
#include "../rwengine.h"
#include "metal.h"
#include "rwmetal.h"

namespace rw {
namespace metal {

extern bool drawMesh(const Vertex *vertices, size_t count, const uint16_t *indices,
                     size_t indexCount, Raster *texture, const Matrix *world, RGBA color, bool reuse, const Environment &env, const simd_float4 *coords);

static void
instance(ObjPipeline *, Atomic *)
{
}

static void
uninstance(ObjPipeline *, Atomic *)
{
}

static void
skinInstance(ObjPipeline *, Atomic *)
{
}

static void
skinUninstance(ObjPipeline *, Atomic *)
{
}

static V3d
transformPoint(const V3d &v, const Matrix &m)
{
	return {v.x*m.right.x + v.y*m.up.x + v.z*m.at.x + m.pos.x,
	        v.x*m.right.y + v.y*m.up.y + v.z*m.at.y + m.pos.y,
	        v.x*m.right.z + v.y*m.up.z + v.z*m.at.z + m.pos.z};
}

static void
computeSkinMatrices(Atomic *atomic, Skin *skin, std::vector<Matrix> &matrices)
{
	HAnimHierarchy *hierarchy = Skin::getHierarchy(atomic);
	if(!hierarchy || !hierarchy->matrices || !skin->inverseMatrices)
		return;
	int32 count = std::min(skin->numBones, hierarchy->numNodes);
	if(count <= 0)
		return;
	matrices.resize(count);
	bool local = hierarchy->flags & HAnimHierarchy::LOCALSPACEMATRICES;
	Matrix inverseAtomic;
	if(!local)
		Matrix::invert(&inverseAtomic, atomic->getFrame()->getLTM());
	for(int32 i = 0; i < count; i++) {
		Matrix bind, bone;
		std::memcpy(&bind, skin->inverseMatrices + i*16, sizeof(bind));
		bind.flags = 0;
		if(local)
			bone = hierarchy->matrices[i];
		else
			Matrix::mult(&bone, &hierarchy->matrices[i], &inverseAtomic);
		Matrix::mult(&matrices[i], &bind, &bone);
	}
}

void
renderEnvironment(Atomic *atomic, EnvironmentCallback callback)
{
	if(!atomic || !atomic->geometry || !atomic->getFrame())
		return;
	Geometry *geometry = atomic->geometry;
	if(geometry->numVertices <= 0 || geometry->numVertices > 65536 ||
	   geometry->numMorphTargets < 1 || !geometry->morphTargets || !geometry->morphTargets[0].vertices)
		return;
	const bool prelit = (geometry->flags & Geometry::PRELIT) != 0;
	const bool textured = geometry->numTexCoordSets > 0 && geometry->texCoords[0];
	static thread_local std::vector<Vertex> vertices;
	vertices.resize(geometry->numVertices);
	Skin *skin = Skin::get(geometry);
	static thread_local std::vector<Matrix> skinMatrices;
	skinMatrices.clear();
	if(skin && skin->weights && skin->indices)
		computeSkinMatrices(atomic, skin, skinMatrices);
	for(int32 i = 0; i < geometry->numVertices; i++) {
		V3d position = geometry->morphTargets[0].vertices[i];
		if(!skinMatrices.empty()) {
			float total = 0.0f;
			V3d skinned = {0.0f, 0.0f, 0.0f};
			const float *weights = &skin->weights[i*4];
			const uint8 *indices = &skin->indices[i*4];
			for(int32 n = 0; n < 4; n++)
				if(weights[n] > 0.0f && std::isfinite(weights[n]) && indices[n] < skinMatrices.size()) {
					total += weights[n];
					V3d transformed = transformPoint(position, skinMatrices[indices[n]]);
					skinned.x += transformed.x * weights[n];
					skinned.y += transformed.y * weights[n];
					skinned.z += transformed.z * weights[n];
				}
			if(total > 0.0f && std::isfinite(total)) {
				V3d result = {skinned.x / total, skinned.y / total, skinned.z / total};
				if(std::isfinite(result.x) && std::isfinite(result.y) && std::isfinite(result.z))
					position = result;
			}
		}
		Vertex &vertex = vertices[size_t(i)];
		vertex.x = position.x;
		vertex.y = position.y;
		vertex.z = position.z;
		vertex.w = 1.0f;
		const RGBA base = prelit && geometry->colors ? geometry->colors[i] : makeRGBA(255,255,255,255);
		vertex.r = base.red;
		vertex.g = base.green;
		vertex.b = base.blue;
		vertex.a = base.alpha;


		vertex.u = textured ? geometry->texCoords[0][i].u : 0.0f;
		vertex.v = textured ? geometry->texCoords[0][i].v : 0.0f;
	}

	const Matrix *world = atomic->getFrame()->getLTM();
	const RGBA white = makeRGBA(255, 255, 255, 255);
	bool uploaded = false;
	auto draw = [&](Material *material, const uint16 *indices, size_t count) {
		if(!indices || count < 3 || count % 3)
			return;
		const RGBA tint = material ? material->color : white;
		Raster *texture = material && material->texture ? material->texture->raster : nullptr;
		Environment env = callback && material ? callback(atomic, material) : Environment{};
		static thread_local std::vector<simd_float4> coords;
		auto *normals = geometry->morphTargets[0].normals;
		auto *uv = geometry->numTexCoordSets > 1 ? geometry->texCoords[1] : nullptr;
		if(env.texture && env.strength > 0 && engine->currentCamera && (env.secondUV ? uv != nullptr : normals != nullptr)){
			const Matrix *cam = engine->currentCamera->getFrame()->getLTM();
			coords.resize(vertices.size());
			for(size_t i = 0; i < vertices.size(); i++){
				if(env.secondUV){
					coords[i] = simd_make_float4(uv[i].u + env.offsetX, uv[i].v + env.offsetY, 1, 0);
				}else{
					V3d n;
					V3d::transformVectors(&n, &normals[i], 1, world);
					float z = dot(n, cam->at);
					coords[i] = simd_make_float4(-dot(n, cam->right)*env.scaleX + z*env.offsetX,
					                            dot(n, cam->up)*env.scaleY + z*env.offsetY, z, 0);
				}
			}
		}else env = {};
		if(drawMesh(vertices.data(), vertices.size(), indices, count, texture, world, tint, uploaded, env, env.texture ? coords.data() : nullptr))
			uploaded = true;
	};

	MeshHeader *header = geometry->meshHeader;
	if((!header || (header->flags & MeshHeader::TRISTRIP)) &&
	   geometry->triangles && geometry->numTriangles > 0 && geometry->matList.numMaterials > 0) {
		static thread_local std::vector<std::vector<uint16>> batches;
		const size_t materials = geometry->matList.numMaterials;
		if(batches.size() < materials) batches.resize(materials);
		for(size_t i = 0; i < materials; i++) batches[i].clear();
		for(int32 i = 0; i < geometry->numTriangles; i++) {
			const Triangle &tri = geometry->triangles[i];
			if(size_t(tri.matId) < materials) {
				auto &batch = batches[tri.matId];
				batch.insert(batch.end(), tri.v, tri.v + 3);
			}
		}
		for(size_t i = 0; i < materials; i++)
			draw(geometry->matList.materials[i], batches[i].data(), batches[i].size());
		return;
	}
	if(!header)
		return;
	std::vector<uint16> triangles;
	Mesh *mesh = header->getMeshes();
	for(uint16 i = 0; i < header->numMeshes; i++, mesh++) {
		if(!mesh->indices || mesh->numIndices < 3)
			continue;
		if(!(header->flags & MeshHeader::TRISTRIP)) {
			draw(mesh->material, mesh->indices, mesh->numIndices);
			continue;
		}
		triangles.clear();
		uint32 start = 0;
		for(uint32 n = 0; n < mesh->numIndices; n++) {
			uint16 c = mesh->indices[n];
			if(c >= vertices.size()) {
				start = n + 1;
				continue;
			}
			if(n - start < 2)
				continue;
			uint16 a = mesh->indices[n - 2], b = mesh->indices[n - 1];
			if(a == b || b == c || a == c)
				continue;
			if((n - start) & 1)
				std::swap(a, b);
			triangles.insert(triangles.end(), {a, b, c});
		}
		draw(mesh->material, triangles.data(), triangles.size());
	}
}

static void
render(ObjPipeline *, Atomic *atomic)
{
	renderEnvironment(atomic, nullptr);
}

static void
skinRender(ObjPipeline *pipe, Atomic *atomic)
{
	render(pipe, atomic);
}

ObjPipeline *
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->init(PLATFORM_METAL);
	pipe->pluginID = ID_SKIN;
	pipe->pluginData = 1;
	pipe->impl.instance = skinInstance;
	pipe->impl.uninstance = skinUninstance;
	pipe->impl.render = skinRender;
	return pipe;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_METAL, 0, ID_SKIN,
		[](void *o, int32, int32){
			skinGlobals.pipelines[PLATFORM_METAL] = makeSkinPipeline();
			return o;
		}, [](void *o, int32, int32){
			static_cast<ObjPipeline*>(skinGlobals.pipelines[PLATFORM_METAL])->destroy();
			skinGlobals.pipelines[PLATFORM_METAL] = nil;
			return o;
		});
}

void
initMatFX(void)
{
	Driver::registerPlugin(PLATFORM_METAL, 0, ID_MATFX,
		[](void *o, int32, int32){
			matFXGlobals.pipelines[PLATFORM_METAL] = makeDefaultPipeline();
			return o;
		}, [](void *o, int32, int32){
			static_cast<ObjPipeline*>(matFXGlobals.pipelines[PLATFORM_METAL])->destroy();
			matFXGlobals.pipelines[PLATFORM_METAL] = nil;
			return o;
		});
}

ObjPipeline *
makeDefaultPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->init(PLATFORM_METAL);
	pipe->impl.instance = instance;
	pipe->impl.uninstance = uninstance;
	pipe->impl.render = render;
	return pipe;
}

}
}
