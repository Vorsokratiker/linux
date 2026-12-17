// SPDX-License-Identifier: GPL-2.0-only OR MIT
/*
 * CPU memory and fabric requests to the T8122 power management processor.
 *
 * Once the PMP runs (g15_pmp) it sets the memory (DCS) and fabric (SOC)
 * clocks from what the devices ask for. The GPU and display firmware send
 * their own requests; for the CPU clusters the OS has to, or the CPUs run on
 * the slowest memory clock (21 instead of 97 GB/s).
 *
 * The request is one 64-bit word per device in the PMP's report table
 * (SOC-DEV-DVFS, index 0x110 up), as ApplePMGR writes it on macOS 14.8.3
 * (_pmpWriteDashBoardSetDeviceConstraint): BIT(61) valid, DCS level << 48,
 * SOC level << 32. The index counts the ADT's soc-device entries that have
 * one (word +44 set): EACC0 is 0, PACC0 is 1. Writes go to the update space,
 * reads to the table.
 *
 * Policy: a cluster asks for the top level while one of its CPUs is busy and
 * for a middle one otherwise, which costs no measurable idle power (the top
 * level costs 0.4 W). Every CPU samples its own idle time every 10 ms with a
 * deferrable timer, so that sampling never wakes an idle CPU; a busy CPU uses
 * a normal timer, so that its request is withdrawn after it goes idle.
 */
#include <linux/cpu.h>
#include <linux/cpufreq.h>
#include <linux/cpuhotplug.h>
#include <linux/io.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/percpu.h>
#include <linux/spinlock.h>
#include <linux/suspend.h>
#include <linux/timer.h>
#include <linux/workqueue.h>

#define PTD_TABLE	0x2d03c0000ULL
#define PTD_UPDATE	0x2d03d0000ULL
#define PTD_READY	0x1
#define PTD_DVFS_STATE	0x8
#define PTD_DVFS_REQ	0x110
#define REQ_VALID	BIT_ULL(61)
#define DCS_MAX		4
#define SOC_MAX		2

#define SAMPLE_MS	10
/* Samples further apart than this say nothing about the present load. */
#define SAMPLE_MAX_US	(4 * SAMPLE_MS * USEC_PER_MSEC)
/* Quiet samples before a CPU no longer counts as busy */
#define HOLD_SAMPLES	5
#define READY_POLL_MS	100
#define READY_POLLS	100

enum { EACC0, PACC0, NR_CLUSTERS };

static unsigned int busy_level = 0x42;
module_param(busy_level, uint, 0444);
MODULE_PARM_DESC(busy_level, "Request of a busy cluster: memory level << 4 | fabric level (default 0x42)");

static unsigned int idle_level = 0x21;
module_param(idle_level, uint, 0444);
MODULE_PARM_DESC(idle_level, "Request of a quiet cluster (default 0x21)");

static unsigned int busy_percent = 25;
module_param(busy_percent, uint, 0444);
MODULE_PARM_DESC(busy_percent, "Share of a 10 ms sample from which a CPU counts as busy (default 25)");

struct sampler {
	struct timer_list lazy;		/* deferrable, while the CPU is quiet */
	struct timer_list prompt;	/* while the CPU is busy */
	u64 idle_us, wall_us;
	unsigned int hold;
	int cpu;
	u8 cluster;
	bool on;
};

static DEFINE_PER_CPU(struct sampler, samplers);
static void __iomem *table, *update;
static DEFINE_RAW_SPINLOCK(lock);
static struct cpumask busy[NR_CLUSTERS];
static unsigned int sent[NR_CLUSTERS];
static bool suspended;
static int hp_state = -1;
static bool pm_registered;
static unsigned int polls;

static u64 ptd_read(unsigned int idx)
{
	return readq(table + idx * 16);
}

/* With `lock` held */
static void request(int cluster)
{
	unsigned int l = cpumask_empty(&busy[cluster]) ? idle_level : busy_level;

	if (suspended)
		l = 0;
	if (l == sent[cluster])
		return;
	writeq(REQ_VALID | (u64)(l >> 4) << 48 | (u64)(l & 0xf) << 32,
	       update + (PTD_DVFS_REQ + cluster) * 8);
	sent[cluster] = l;
}

static void set_busy(struct sampler *s, bool on)
{
	unsigned long flags;

	raw_spin_lock_irqsave(&lock, flags);
	if (on)
		cpumask_set_cpu(s->cpu, &busy[s->cluster]);
	else
		cpumask_clear_cpu(s->cpu, &busy[s->cluster]);
	request(s->cluster);
	raw_spin_unlock_irqrestore(&lock, flags);
}

static void arm(struct sampler *s)
{
	struct timer_list *t = s->hold ? &s->prompt : &s->lazy;

	t->expires = jiffies + msecs_to_jiffies(SAMPLE_MS);
	add_timer_on(t, s->cpu);
}

static void sample(struct sampler *s)
{
	u64 wall, idle = get_cpu_idle_time(s->cpu, &wall, 0);
	u64 dw = wall - s->wall_us, di = idle - s->idle_us;

	s->wall_us = wall;
	s->idle_us = idle;
	if (dw && dw <= SAMPLE_MAX_US && (di >= dw ? 0 : dw - di) * 100 >= dw * busy_percent) {
		if (!s->hold)
			set_busy(s, true);
		s->hold = HOLD_SAMPLES;
	} else if (s->hold && !--s->hold) {
		set_busy(s, false);
	}
	if (READ_ONCE(s->on))
		arm(s);
}

static void lazy_fn(struct timer_list *t)
{
	struct sampler *s = timer_container_of(s, t, lazy);

	sample(s);
}

static void prompt_fn(struct timer_list *t)
{
	struct sampler *s = timer_container_of(s, t, prompt);

	sample(s);
}

static int cpu_up_cb(unsigned int cpu)
{
	struct sampler *s = per_cpu_ptr(&samplers, cpu);

	s->hold = 0;
	s->wall_us = 0;
	WRITE_ONCE(s->on, true);
	arm(s);
	return 0;
}

static int cpu_down_cb(unsigned int cpu)
{
	struct sampler *s = per_cpu_ptr(&samplers, cpu);

	WRITE_ONCE(s->on, false);
	/* Each handler can still arm the other timer once. */
	timer_delete_sync(&s->lazy);
	timer_delete_sync(&s->prompt);
	timer_delete_sync(&s->lazy);
	set_busy(s, false);
	return 0;
}

/* While the system sleeps no CPU needs memory. */
static int pm_cb(struct notifier_block *nb, unsigned long event, void *unused)
{
	unsigned long flags;
	bool off;

	switch (event) {
	case PM_SUSPEND_PREPARE:
	case PM_HIBERNATION_PREPARE:
		off = true;
		break;
	case PM_POST_SUSPEND:
	case PM_POST_HIBERNATION:
		off = false;
		break;
	default:
		return NOTIFY_DONE;
	}
	raw_spin_lock_irqsave(&lock, flags);
	suspended = off;
	for (int i = 0; i < NR_CLUSTERS; i++)
		request(i);
	raw_spin_unlock_irqrestore(&lock, flags);
	return NOTIFY_OK;
}

static struct notifier_block pm_nb = { .notifier_call = pm_cb };

static void start_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(start_work, start_fn);

static void start_fn(struct work_struct *work)
{
	unsigned long flags;
	int ret;

	if (!(ptd_read(PTD_READY) & 1)) {
		if (++polls < READY_POLLS)
			schedule_delayed_work(&start_work, msecs_to_jiffies(READY_POLL_MS));
		else
			pr_info("g15_pmp_cpu: the PMP is not running, nothing to do\n");
		return;
	}
	raw_spin_lock_irqsave(&lock, flags);
	for (int i = 0; i < NR_CLUSTERS; i++)
		request(i);
	raw_spin_unlock_irqrestore(&lock, flags);
	ret = cpuhp_setup_state(CPUHP_AP_ONLINE_DYN, "drm/asahi:g15_pmp_cpu",
				cpu_up_cb, cpu_down_cb);
	if (ret < 0) {
		pr_err("g15_pmp_cpu: no CPU sampling (%d), requesting the top level for good\n", ret);
		idle_level = busy_level;
		raw_spin_lock_irqsave(&lock, flags);
		for (int i = 0; i < NR_CLUSTERS; i++)
			request(i);
		raw_spin_unlock_irqrestore(&lock, flags);
	}
	hp_state = ret;
	pm_registered = !register_pm_notifier(&pm_nb);
	pr_info("g15_pmp_cpu: requesting memory and fabric levels for the CPU clusters (busy %02x, quiet %02x)\n",
		busy_level, idle_level);
}

static int state_get(char *buf, const struct kernel_param *kp)
{
	if (!table)
		return -ENODEV;
	return sysfs_emit(buf, "ready %llx levels %llx eacc0 %llx (busy cpus %*pbl) pacc0 %llx (busy cpus %*pbl)\n",
			  ptd_read(PTD_READY), ptd_read(PTD_DVFS_STATE),
			  ptd_read(PTD_DVFS_REQ + EACC0), cpumask_pr_args(&busy[EACC0]),
			  ptd_read(PTD_DVFS_REQ + PACC0), cpumask_pr_args(&busy[PACC0]));
}

static const struct kernel_param_ops state_ops = { .get = state_get };
module_param_cb(state, &state_ops, NULL, 0444);
MODULE_PARM_DESC(state, "The PMP's current levels and the requests (read-only)");

static bool level_ok(unsigned int l)
{
	return (l >> 4) <= DCS_MAX && (l & 0xf) <= SOC_MAX;
}

static int __init g15_pmp_cpu_init(void)
{
	struct device_node *pmp;
	unsigned int cpu;

	if (!of_machine_is_compatible("apple,j613"))
		return -ENODEV;
	/*
	 * The table must not be touched while the PMP has no power. The overlay
	 * that adds this node holds its power domain on first.
	 */
	pmp = of_find_compatible_node(NULL, NULL, "apple,t8122-pmp-v2");
	if (!pmp)
		return -ENODEV;
	of_node_put(pmp);
	if (!level_ok(busy_level) || !level_ok(idle_level))
		return -EINVAL;
	for_each_possible_cpu(cpu) {
		struct sampler *s = per_cpu_ptr(&samplers, cpu);
		struct device_node *np = of_get_cpu_node(cpu, NULL);

		s->cpu = cpu;
		s->cluster = of_device_is_compatible(np, "apple,everest") ? PACC0 : EACC0;
		of_node_put(np);
		timer_setup(&s->lazy, lazy_fn, TIMER_DEFERRABLE | TIMER_PINNED);
		timer_setup(&s->prompt, prompt_fn, TIMER_PINNED);
	}
	table = ioremap_np(PTD_TABLE, 0x2000);
	update = ioremap_np(PTD_UPDATE, 0x1000);
	if (!table || !update) {
		if (table)
			iounmap(table);
		if (update)
			iounmap(update);
		return -ENOMEM;
	}
	schedule_delayed_work(&start_work, 0);
	return 0;
}

static void __exit g15_pmp_cpu_exit(void)
{
	unsigned long flags;

	cancel_delayed_work_sync(&start_work);
	if (pm_registered)
		unregister_pm_notifier(&pm_nb);
	if (hp_state >= 0)
		cpuhp_remove_state(hp_state);
	/* Without this driver nobody follows the load: leave the top level. */
	raw_spin_lock_irqsave(&lock, flags);
	idle_level = busy_level;
	suspended = false;
	if (ptd_read(PTD_READY) & 1)
		for (int i = 0; i < NR_CLUSTERS; i++)
			request(i);
	raw_spin_unlock_irqrestore(&lock, flags);
	iounmap(table);
	iounmap(update);
}

module_init(g15_pmp_cpu_init);
module_exit(g15_pmp_cpu_exit);
MODULE_DESCRIPTION("J613: CPU memory and fabric requests to the PMP");
MODULE_LICENSE("Dual MIT/GPL");
