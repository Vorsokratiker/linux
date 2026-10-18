// SPDX-License-Identifier: GPL-2.0
// Helpers for the Asahi 7.1 drm::gpuvm_legacy wrapper, carried by the
// m3gpu G15 port until the driver moves to the upstream gpuvm abstraction.

#include <drm/drm_gpuvm.h>

#ifdef CONFIG_DRM_GPUVM

void rust_helper_drm_gpuvm_exec_unlock(struct drm_gpuvm_exec *vm_exec)
{
	return drm_gpuvm_exec_unlock(vm_exec);
}

void rust_helper_drm_gpuva_init_from_op(struct drm_gpuva *va, struct drm_gpuva_op_map *op)
{
	drm_gpuva_init_from_op(va, op);
}

bool rust_helper_drm_gpuvm_immediate_mode(struct drm_gpuvm *gpuvm)
{
	return drm_gpuvm_immediate_mode(gpuvm);
}

#endif
