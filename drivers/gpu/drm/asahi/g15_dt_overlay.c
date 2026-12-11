// SPDX-License-Identifier: GPL-2.0-only OR MIT
/*
 * Test scaffolding for the J613 (M3 MacBook Air) G15 bring-up: add the GPU
 * nodes to the live device tree so asahi.ko can bind on a kernel booted with
 * m1n1's GPU-less device tree. The nodes come from the runtime DTB that the
 * RAM-boot experiments used (tools/g15_dt_overlay.py).
 *
 * The gfx power domain has no phandle in the boot tree, so one is assigned
 * here before the overlay that references it is applied. The UAT regions sit
 * outside Linux RAM; of_reserved_mem_region_to_resource() falls back to their
 * reg property because they were not reserved at boot.
 *
 * The driver has no suspend support, so the GPU is marked as a wakeup device:
 * the gfx domain (GENPD_FLAG_ACTIVE_WAKEUP) then stays powered across system
 * sleep instead of being cut under the running firmware.
 *
 * The overlay's firmware ABI is macOS 14.7's, so the module refuses to load,
 * before touching the tree, unless m1n1 reports that iBoot loaded exactly
 * that GPU firmware.
 *
 * Not removable: the overlay stays for the life of the boot.
 */

#include <linux/delay.h>
#include <linux/err.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/of_address.h>
#include <linux/of_platform.h>
#include <linux/platform_device.h>
#include <linux/pm_runtime.h>
#include <linux/pm_wakeup.h>
#include <linux/slab.h>

#include "g15_j613_overlay.h"
#include "g15_j613_pmp_overlay.h"

/*
 * The GPU firmware iBoot2 loaded, as m1n1 reports it in /chosen. The OS
 * firmware version is the ABI in the overlay's apple,firmware-version; the
 * iBoot2 string is m1n1's V14_7 entry in src/firmware.c.
 */
#define G15_OS_FW_VERSION	G15_FW_VERSION
#define G15_IBOOT2_VERSION	"iBoot-10151.140.19.700.2"

/*
 * Test hook for the rejection path: an iBoot2 version required on top of the
 * built-in one. Any other value makes the module refuse to load; it cannot
 * admit firmware the built-in check rejects.
 */
static char *expect_iboot2 = G15_IBOOT2_VERSION;
module_param(expect_iboot2, charp, 0444);
MODULE_PARM_DESC(expect_iboot2,
		 "Test hook: also require this iBoot2 version (default " G15_IBOOT2_VERSION ")");

/*
 * keep_ane: the GPU firmware maps the ANE doorbell (HwDataB io_mappings[25]),
 * whose ane_sys power domain nothing claims under Linux, so it is off. Long
 * full-screen runs end in a firmware SError consistent with an access to it.
 * With keep_ane=1 this module adds a node whose only power domain is ane_sys
 * and binds a driver that keeps it runtime-active, holding the domain on.
 */
static bool keep_ane;
module_param(keep_ane, bool, 0444);
MODULE_PARM_DESC(keep_ane, "Keep the ane_sys power domain on (GPU firmware maps the ANE doorbell)");

/*
 * pmp (G2 experiment, research/g15-g2-pmp-bringup-plan.md): also add the PMP,
 * its mailbox and DART (tools/g15_pmp_overlay.py, from this machine's ADT),
 * for the loadable g15_pmp driver. Default off.
 */
static bool pmp;
module_param(pmp, bool, 0444);
MODULE_PARM_DESC(pmp, "Add the PMP nodes (apple,t8122-pmp-v2) for the g15_pmp module");

/*
 * dcs_gate (G2 experiment, research/g15-g2-dcs-gate-plan.md): set the DCS
 * dynamic power gate selector (+0x18 bit 12) on all eight DCS as macOS's
 * _mccSelectDCSDynamicPowerGateMode does, in native order, before any overlay
 * (and so before the PMP can start). All-or-nothing preflight; no restore.
 * dcs_gate=2 runs the same preflight reads and stops before any write.
 */
static uint dcs_gate;
module_param(dcs_gate, uint, 0444);
MODULE_PARM_DESC(dcs_gate, "1: set DCS +0x18 bit 12 on all eight DCS before applying the overlay; 2: preflight reads only");

/*
 * dcs_gate_diag_ms: pause this long after each logged dcs_gate stage, so the
 * line reaches a host streaming the kernel log before the next access (to
 * localize a reset). At most 1000.
 */
static uint dcs_gate_diag_ms;
module_param(dcs_gate_diag_ms, uint, 0444);
MODULE_PARM_DESC(dcs_gate_diag_ms, "Pause after each logged dcs_gate stage (ms, <= 1000)");

static void g15_dcs_pause(void)
{
	if (dcs_gate_diag_ms)
		msleep(dcs_gate_diag_ms);
}

/* DCS0..7 PMGR power states; 0x2d0700350 is AMCC1 (no DCS). */
#define G15_DCS_PS_BASE		0x2d0700330ULL
static const u16 g15_dcs_ps_off[8] = {
	0x00, 0x08, 0x10, 0x18, 0x28, 0x30, 0x38, 0x40,
};
#define G15_DCS_GATE_BEFORE	0x070a0100
#define G15_DCS_GATE_AFTER	0x070a1100

static const u64 g15_dcs_gate_pa[8] = {
	0x220400018, 0x220600018, 0x220800018, 0x220a00018,
	0x222400018, 0x222600018, 0x222800018, 0x222a00018,
};

static int g15_dcs_gate_set(void)
{
	void __iomem *ps, *reg[8] = {};
	u32 st[8], val[8];
	int i, ret = 0;

	if (dcs_gate > 2 || dcs_gate_diag_ms > 1000)
		return -EINVAL;
	pr_info("g15_dt_overlay: DCS stage: power-state reads\n");
	g15_dcs_pause();
	ps = ioremap_np(G15_DCS_PS_BASE, 0x48);
	if (!ps)
		return -ENOMEM;
	for (i = 0; i < 8; i++)
		st[i] = readl(ps + g15_dcs_ps_off[i]);
	iounmap(ps);
	for (i = 0; i < 8; i++) {
		pr_info("g15_dt_overlay: DCS%d power state %#llx = 0x%08x\n", i,
			G15_DCS_PS_BASE + g15_dcs_ps_off[i], st[i]);
		g15_dcs_pause();
		if (((st[i] >> 4) & 0xf) != 0xf)
			ret = -EIO;
	}
	if (ret) {
		pr_err("g15_dt_overlay: DCS not all powered; no DCS reads or writes\n");
		return ret;
	}

	for (i = 0; i < 8; i++) {
		reg[i] = ioremap_np(g15_dcs_gate_pa[i], 4);
		if (!reg[i]) {
			ret = -ENOMEM;
			goto out;
		}
		pr_info("g15_dt_overlay: DCS stage: read %#llx\n", g15_dcs_gate_pa[i]);
		g15_dcs_pause();
		val[i] = readl(reg[i]);
		pr_info("g15_dt_overlay: DCS %#llx = 0x%08x\n", g15_dcs_gate_pa[i], val[i]);
		g15_dcs_pause();
		if (val[i] != G15_DCS_GATE_BEFORE)
			ret = -EIO;
	}
	if (ret) {
		pr_err("g15_dt_overlay: DCS gate preflight failed; no writes\n");
		goto out;
	}
	if (dcs_gate == 2) {
		pr_info("g15_dt_overlay: DCS gate dry run complete 8/8 (no writes)\n");
		goto out;
	}

	for (i = 0; i < 8; i++) {
		pr_info("g15_dt_overlay: DCS stage: write %d/8 %#llx\n", i + 1, g15_dcs_gate_pa[i]);
		g15_dcs_pause();
		writel(G15_DCS_GATE_AFTER, reg[i]);
		val[i] = readl(reg[i]);
		pr_info("g15_dt_overlay: DCS %#llx readback 0x%08x\n", g15_dcs_gate_pa[i], val[i]);
		g15_dcs_pause();
		if (val[i] != G15_DCS_GATE_AFTER) {
			pr_err("g15_dt_overlay: DCS %#llx readback 0x%08x after write %d/8; reboot\n",
			       g15_dcs_gate_pa[i], val[i], i + 1);
			ret = -EIO;
			goto out;
		}
	}
	pr_info("g15_dt_overlay: DCS gate set 8/8\n");
out:
	for (i = 0; i < 8; i++)
		if (reg[i])
			iounmap(reg[i]);
	return ret;
}

static struct of_changeset g15_keep_cs;
static bool g15_keep_applied;
static bool g15_keep_driver_registered;

static int g15_keep_power_probe(struct platform_device *pdev)
{
	int ret;

	pm_runtime_enable(&pdev->dev);
	ret = pm_runtime_resume_and_get(&pdev->dev);
	if (ret) {
		pm_runtime_disable(&pdev->dev);
		return ret;
	}
	dev_info(&pdev->dev, "holding its power domain on\n");
	return 0;
}

static void g15_keep_power_remove(struct platform_device *pdev)
{
	pm_runtime_put_sync(&pdev->dev);
	pm_runtime_disable(&pdev->dev);
}

static const struct of_device_id g15_keep_power_ids[] = {
	{ .compatible = "m3gpu,g15-keep-power" },
	{}
};

static struct platform_driver g15_keep_power_driver = {
	.probe = g15_keep_power_probe,
	.remove = g15_keep_power_remove,
	.driver = {
		.name = "g15-keep-power",
		.of_match_table = g15_keep_power_ids,
	},
};

/* The ane_sys pmgr power-state node, found by its label. */
static struct device_node *g15_find_pwrstate(const char *want)
{
	struct device_node *np;
	const char *label;

	for_each_compatible_node(np, NULL, "apple,t8122-pmgr-pwrstate") {
		if (!of_property_read_string(np, "label", &label) && !strcmp(label, want))
			return np;
	}
	return NULL;
}

static int g15_keep_driver_get(void)
{
	int ret = 0;

	if (!g15_keep_driver_registered) {
		ret = platform_driver_register(&g15_keep_power_driver);
		g15_keep_driver_registered = !ret;
	}
	return ret;
}

static int g15_keep_ane_on(void)
{
	struct device_node *ane, *soc, *np;
	int ret;

	ane = g15_find_pwrstate("ane_sys");
	if (!ane) {
		pr_err("g15_dt_overlay: ane_sys power domain not found\n");
		return -ENODEV;
	}
	/* Like gfx, it may have no phandle in the live tree; give it one. */
	if (!ane->phandle) {
		struct device_node *other = of_find_node_by_phandle(G15_GFX_PHANDLE + 1);

		of_node_put(other);
		if (other) {
			pr_err("g15_dt_overlay: phandle 0x%x unavailable\n", G15_GFX_PHANDLE + 1);
			of_node_put(ane);
			return -EBUSY;
		}
		ane->phandle = G15_GFX_PHANDLE + 1;
	}
	ret = g15_keep_driver_get();
	if (ret) {
		of_node_put(ane);
		return ret;
	}
	soc = of_find_node_by_path("/soc");
	of_changeset_init(&g15_keep_cs);
	np = soc ? of_changeset_create_node(&g15_keep_cs, soc, "g15-keep-ane") : NULL;
	ret = np ? 0 : -ENOMEM;
	if (!ret)
		ret = of_changeset_add_prop_string(&g15_keep_cs, np, "compatible",
						   "m3gpu,g15-keep-power");
	if (!ret)
		ret = of_changeset_add_prop_u32(&g15_keep_cs, np, "power-domains", ane->phandle);
	if (!ret)
		ret = of_changeset_apply(&g15_keep_cs);
	of_node_put(np);
	of_node_put(soc);
	of_node_put(ane);
	if (ret) {
		of_changeset_destroy(&g15_keep_cs);
		pr_err("g15_dt_overlay: keep_ane failed: %d\n", ret);
		return ret;
	}
	g15_keep_applied = true;
	pr_info("g15_dt_overlay: ane_sys held on\n");
	return 0;
}

/* Give a pmgr power-state node, found by label, the fixed phandle the PMP overlay uses. */
static int g15_pin_pwrstate(const char *label, phandle want)
{
	struct device_node *np = g15_find_pwrstate(label), *other;
	int ret = 0;

	if (!np) {
		pr_err("g15_dt_overlay: %s power domain not found\n", label);
		return -ENODEV;
	}
	other = of_find_node_by_phandle(want);
	of_node_put(other);
	if ((np->phandle && np->phandle != want) || (other && other != np)) {
		pr_err("g15_dt_overlay: %s phandle 0x%x unavailable\n", label, want);
		ret = -EBUSY;
	} else {
		np->phandle = want;
	}
	of_node_put(np);
	return ret;
}

static struct of_changeset g15_pmp_keep_cs;
static bool g15_pmp_keep_applied;

/* Is the keep-power node at /soc/<name> bound (its domain held on)? */
static bool g15_keep_bound(const char *path)
{
	struct device_node *np = of_find_node_by_path(path);
	struct platform_device *pdev = np ? of_find_device_by_node(np) : NULL;
	bool bound = false;

	if (pdev) {
		/* The lock also waits for a probe still in progress. */
		device_lock(&pdev->dev);
		bound = device_is_bound(&pdev->dev);
		device_unlock(&pdev->dev);
		put_device(&pdev->dev);
	}
	of_node_put(np);
	return bound;
}

/*
 * genpd attaches a device automatically only when it names exactly one power
 * domain, so PMP and PMS_SRAM are each held by their own keep-power node,
 * and both must be bound before any PMP node exists.
 */
static int g15_keep_pmp_domains(void)
{
	static const struct { const char *name; phandle ph; } keep[] = {
		{ "g15-keep-pmp", G15_PMP_PS_PHANDLE },
		{ "g15-keep-pms-sram", G15_PMS_SRAM_PS_PHANDLE },
	};
	struct device_node *soc, *np;
	int i, ret;

	ret = g15_keep_driver_get();
	if (ret)
		return ret;
	soc = of_find_node_by_path("/soc");
	if (!soc)
		return -ENODEV;
	of_changeset_init(&g15_pmp_keep_cs);
	for (i = 0; i < ARRAY_SIZE(keep) && !ret; i++) {
		np = of_changeset_create_node(&g15_pmp_keep_cs, soc, keep[i].name);
		ret = np ? 0 : -ENOMEM;
		if (!ret)
			ret = of_changeset_add_prop_string(&g15_pmp_keep_cs, np, "compatible",
							   "m3gpu,g15-keep-power");
		if (!ret)
			ret = of_changeset_add_prop_u32(&g15_pmp_keep_cs, np, "power-domains", keep[i].ph);
		of_node_put(np);
	}
	if (!ret)
		ret = of_changeset_apply(&g15_pmp_keep_cs);
	of_node_put(soc);
	if (ret) {
		of_changeset_destroy(&g15_pmp_keep_cs);
		return ret;
	}
	g15_pmp_keep_applied = true;
	if (!g15_keep_bound("/soc/g15-keep-pmp") || !g15_keep_bound("/soc/g15-keep-pms-sram")) {
		pr_err("g15_dt_overlay: PMP/PMS_SRAM holds not bound\n");
		return -ENODEV;
	}
	pr_info("g15_dt_overlay: PMP and PMS_SRAM held on\n");
	return 0;
}

/* Undo g15_pin_pwrstate() for a label (only if it holds our phandle). */
static void g15_unpin_pwrstate(const char *label, phandle want)
{
	struct device_node *np = g15_find_pwrstate(label);

	if (np && np->phandle == want)
		np->phandle = 0;
	of_node_put(np);
}

/*
 * Pre-start rollback when the PMP nodes cannot be added: nothing of this
 * module may stay registered or referenced once init fails.
 */
static void g15_rollback(int gpu_ovcs_id, struct device_node *gfx)
{
	if (g15_pmp_keep_applied) {
		of_changeset_revert(&g15_pmp_keep_cs);
		of_changeset_destroy(&g15_pmp_keep_cs);
		g15_pmp_keep_applied = false;
	}
	if (g15_keep_applied) {
		of_changeset_revert(&g15_keep_cs);
		of_changeset_destroy(&g15_keep_cs);
		g15_keep_applied = false;
	}
	if (g15_keep_driver_registered) {
		platform_driver_unregister(&g15_keep_power_driver);
		g15_keep_driver_registered = false;
	}
	g15_unpin_pwrstate("pmp", G15_PMP_PS_PHANDLE);
	g15_unpin_pwrstate("pms_sram", G15_PMS_SRAM_PS_PHANDLE);
	if (gpu_ovcs_id)
		of_overlay_remove(&gpu_ovcs_id);
	gfx->phandle = 0;
	pr_err("g15_dt_overlay: rolled back\n");
}

static int g15_add_pmp(void)
{
	int ovcs_id = 0;
	int ret;

	ret = g15_pin_pwrstate("pmp", G15_PMP_PS_PHANDLE);
	if (!ret)
		ret = g15_pin_pwrstate("pms_sram", G15_PMS_SRAM_PS_PHANDLE);
	if (!ret)
		ret = g15_keep_pmp_domains();
	if (!ret)
		ret = of_overlay_fdt_apply(g15_pmp_overlay, sizeof(g15_pmp_overlay), &ovcs_id, NULL);
	if (ret) {
		pr_err("g15_dt_overlay: PMP nodes not added: %d\n", ret);
		if (ovcs_id)
			of_overlay_remove(&ovcs_id);
		return ret;
	}
	pr_info("g15_dt_overlay: J613 PMP nodes added (changeset %d)\n", ovcs_id);
	return 0;
}

static bool g15_chosen_is(const char *prop, const char *want)
{
	const char *found = NULL;

	if (!of_property_read_string(of_chosen, prop, &found) && !strcmp(found, want))
		return true;
	pr_err("g15_dt_overlay: unrecognised GPU firmware: /chosen %s is \"%s\", expected \"%s\"\n",
	       prop, found ?: "<absent or invalid>", want);
	return false;
}

static bool g15_firmware_known(void)
{
	return g15_chosen_is("asahi,os-fw-version", G15_OS_FW_VERSION) &&
	       g15_chosen_is("asahi,iboot2-version", G15_IBOOT2_VERSION) &&
	       g15_chosen_is("asahi,iboot2-version", expect_iboot2);
}

/* The UAT regions were not reserved at boot, so they must not be Linux RAM. */
static int g15_check_regions(void)
{
	static const char *const names[] = {
		"uat-ttbs", "uat-pagetables", "uat-shared-l2", "uat-handoff",
	};
	struct device_node *rmem, *np;
	struct resource res;
	int i, ret = 0;

	rmem = of_find_node_by_path("/reserved-memory");
	for (i = 0; i < ARRAY_SIZE(names) && !ret; i++) {
		np = of_get_child_by_name(rmem, names[i]);
		ret = np ? of_address_to_resource(np, 0, &res) : -ENOENT;
		if (!ret && region_intersects(res.start, resource_size(&res), IORESOURCE_SYSTEM_RAM,
					      IORES_DESC_NONE) != REGION_DISJOINT) {
			pr_err("g15_dt_overlay: %s %pR overlaps System RAM\n", names[i], &res);
			ret = -EFAULT;
		}
		of_node_put(np);
	}
	of_node_put(rmem);
	return ret;
}

/*
 * The overlay's UAT regions are those of a 16 GB J613. A patched m1n1
 * passes the regions iBoot placed for this machine in /chosen
 * (asahi,gpu-uat-*: <base size> as 64-bit cells, from Apple's device tree);
 * use them so one kernel works on every RAM size. The built-in reg values
 * each occur exactly once in the overlay blob, so they are replaced in a
 * copy. Sizes must match the built-in ones (they do not depend on RAM
 * size); anything unexpected keeps the built-in values.
 */
static const struct {
	const char *chosen;
	u64 base, size;
} g15_uat_regions[] = {
	{ "asahi,gpu-uat-handoff",    0x103fff70000ULL, 0x4000 },
	{ "asahi,gpu-uat-shared-l2",  0x103fff74000ULL, 0x4000 },
	{ "asahi,gpu-uat-pagetables", 0x103fff78000ULL, 0x40000 },
	{ "asahi,gpu-uat-ttbs",       0x103fffb8000ULL, 0x4000 },
};

static u8 *g15_overlay_for_this_ram(void)
{
	struct device_node *chosen = of_find_node_by_path("/chosen");
	u8 *blob;
	int i, from_boot = 0;

	blob = kmemdup(g15_overlay, sizeof(g15_overlay), GFP_KERNEL);
	if (!blob) {
		of_node_put(chosen);
		return NULL;
	}

	for (i = 0; i < ARRAY_SIZE(g15_uat_regions); i++) {
		__be64 want[2], got[2];
		u64 cells[2];
		u8 *hit = NULL, *p;

		if (!chosen || of_property_read_u64_array(chosen, g15_uat_regions[i].chosen,
							  cells, 2))
			continue;
		if (cells[1] != g15_uat_regions[i].size || cells[0] < 0x10000000000ULL) {
			pr_warn("g15_dt_overlay: %s = %#llx + %#llx unexpected; using built-in\n",
				g15_uat_regions[i].chosen, cells[0], cells[1]);
			continue;
		}
		want[0] = cpu_to_be64(g15_uat_regions[i].base);
		want[1] = cpu_to_be64(g15_uat_regions[i].size);
		got[0] = cpu_to_be64(cells[0]);
		got[1] = cpu_to_be64(cells[1]);
		for (p = blob; p + sizeof(want) <= blob + sizeof(g15_overlay); p++) {
			if (memcmp(p, want, sizeof(want)))
				continue;
			if (hit) {
				hit = ERR_PTR(-EEXIST);
				break;
			}
			hit = p;
		}
		if (IS_ERR_OR_NULL(hit)) {
			pr_warn("g15_dt_overlay: %s not found once in overlay; using built-in\n",
				g15_uat_regions[i].chosen);
			continue;
		}
		memcpy(hit, got, sizeof(got));
		from_boot++;
	}
	of_node_put(chosen);

	if (from_boot == ARRAY_SIZE(g15_uat_regions))
		pr_info("g15_dt_overlay: GPU memory regions from the boot loader\n");
	else if (!from_boot)
		pr_info("g15_dt_overlay: boot loader passed no GPU memory regions; using the 16 GB values\n");
	else
		pr_warn("g15_dt_overlay: only %d of %zu GPU memory regions from the boot loader\n",
			from_boot, ARRAY_SIZE(g15_uat_regions));
	return blob;
}

static int __init g15_dt_overlay_init(void)
{
	struct device_node *gfx, *aic, *gpu, *other;
	struct platform_device *pdev;
	const char *label;
	u8 *overlay;
	int ovcs_id = 0;
	int ret;

	if (!of_machine_is_compatible("apple,j613"))
		return -ENODEV;

	if (!g15_firmware_known())
		return -ENODEV;

	gpu = of_find_node_by_path("/soc/gpu@292400000");
	if (gpu) {
		of_node_put(gpu);
		pr_info("g15_dt_overlay: GPU node already present\n");
		return -EEXIST;
	}

	if (dcs_gate) {
		ret = g15_dcs_gate_set();
		if (ret)
			return ret;
	}

	aic = of_find_node_by_path(G15_AIC_PATH);
	ret = aic && aic->phandle == G15_AIC_PHANDLE ? 0 : -ENODEV;
	of_node_put(aic);
	if (ret) {
		pr_err("g15_dt_overlay: AIC phandle mismatch\n");
		return ret;
	}

	gfx = of_find_node_by_path(G15_GFX_PATH);
	if (!gfx || !of_device_is_compatible(gfx, "apple,t8122-pmgr-pwrstate") ||
	    of_property_read_string(gfx, "label", &label) || strcmp(label, "gfx")) {
		pr_err("g15_dt_overlay: gfx power domain not found\n");
		of_node_put(gfx);
		return -ENODEV;
	}
	other = of_find_node_by_phandle(G15_GFX_PHANDLE);
	of_node_put(other);
	if ((gfx->phandle && gfx->phandle != G15_GFX_PHANDLE) || (other && other != gfx)) {
		pr_err("g15_dt_overlay: phandle 0x%x unavailable\n", G15_GFX_PHANDLE);
		of_node_put(gfx);
		return -EBUSY;
	}
	gfx->phandle = G15_GFX_PHANDLE;

	overlay = g15_overlay_for_this_ram();
	ret = overlay ? of_overlay_fdt_apply(overlay, sizeof(g15_overlay), &ovcs_id, NULL)
		      : -ENOMEM;
	kfree(overlay);
	if (!ret)
		ret = g15_check_regions();
	if (ret) {
		pr_err("g15_dt_overlay: apply failed: %d\n", ret);
		if (ovcs_id)
			of_overlay_remove(&ovcs_id);
		gfx->phandle = 0;
		of_node_put(gfx);
		return ret;
	}

	gpu = of_find_node_by_path("/soc/gpu@292400000");
	pdev = of_find_device_by_node(gpu);
	of_node_put(gpu);
	if (pdev) {
		device_init_wakeup(&pdev->dev, true);
		put_device(&pdev->dev);
	} else {
		pr_warn("g15_dt_overlay: no GPU platform device; sleep will cut GPU power\n");
	}

	pr_info("g15_dt_overlay: J613 GPU nodes added (changeset %d)\n", ovcs_id);
	if (keep_ane)
		g15_keep_ane_on();
	if (pmp) {
		ret = g15_add_pmp();
		if (ret) {
			g15_rollback(ovcs_id, gfx);
			of_node_put(gfx);
			return ret;
		}
	}
	of_node_put(gfx);
	return 0;
}
module_init(g15_dt_overlay_init);

MODULE_DESCRIPTION("J613 G15 GPU device tree overlay (test scaffolding)");
MODULE_LICENSE("Dual MIT/GPL");
