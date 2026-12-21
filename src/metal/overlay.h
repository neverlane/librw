#pragma once
namespace rw { namespace metal {
using OverlayCallback = void (*)(void *, void *, void *);
void setOverlayCallback(OverlayCallback callback);
void *getDevice();
void withAutoreleasePool(void (*run)(void *), void *context);
template<class F> void withAutoreleasePool(F run)
{
	withAutoreleasePool([](void *context){ (*static_cast<F*>(context))(); }, &run);
}
} }
