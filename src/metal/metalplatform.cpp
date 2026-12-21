#include "../../rw.h"

namespace rw {
namespace metal {

static void*
driverOpen(void *o, int32, int32)
{
	Driver *driver = (Driver*)o;
	driver->defaultPipeline = makeDefaultPipeline();
	initRasterDriver(driver);
	return o;
}

static void*
driverClose(void *o, int32, int32)
{
	Driver *driver = (Driver*)o;
	if(driver->defaultPipeline && driver->defaultPipeline != engine->dummyDefaultPipeline)
		driver->defaultPipeline->destroy();
	driver->defaultPipeline = engine->dummyDefaultPipeline;
	return o;
}

void
registerPlatformPlugins(void)
{
	Driver::registerPlugin(PLATFORM_METAL, 0, PLATFORM_METAL,
	                       driverOpen, driverClose);
	registerRasterPlugin();
}

}
}
