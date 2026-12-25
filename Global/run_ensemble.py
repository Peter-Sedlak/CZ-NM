"""
run_ensemble.py - CZ-NM 10-Member Global Coupled Ensemble Runner
Orchestrates sequential GPU execution of N ensemble members without modifying any CUDA .cu kernels:
  - Member 0 (mem_000.nc): Unperturbed deterministic control run (optionally up to 180 days).
  - Members 1..N-1 (mem_001.nc .. mem_009.nc): Perturbed initial conditions (balanced 3D atmosphere,
    open-ocean SST, seasonal soil moisture) + SPPT stochastic physics tendencies (default: 120 days).

Usage Examples:
    # 30-day test of all 10 members (12-hourly output):
    python run_ensemble.py --days 30 --members 10

    # Production run: 180d control + 9 perturbed members to 120d:
    python run_ensemble.py --control_days 180 --days 120 --members 10

    # Resume an interrupted ensemble run (skips already completed members):
    python run_ensemble.py --days 120 --members 10 --resume
"""

import os
import sys
import time
import argparse
import subprocess
import numpy as np
import netCDF4 as nc

from src.platform_paths import default_global_out_dir


def detect_analysis_date(init_path):
    if init_path and os.path.exists(init_path):
        try:
            meta = np.load(init_path, allow_pickle=True)
            if "date_str" in meta:
                return str(meta["date_str"])
        except Exception:
            pass
    return "coldstart"


def is_member_complete(nc_path, target_days, out_hours, out_schedule="adaptive"):
    if not os.path.exists(nc_path) or os.path.getsize(nc_path) < 1024 * 1024:
        return False
    try:
        with nc.Dataset(nc_path, "r") as ds:
            times = ds.variables["time"][:]
            if len(times) < 2:
                return False
            if out_schedule == "adaptive":
                step_d = 0.5 if float(target_days) > 14.0 else (0.25 if float(target_days) > 7.0 else 0.125)
            else:
                step_d = float(out_hours) / 24.0
            tol = max(0.05, step_d + 0.02)
            return float(times[-1]) >= (float(target_days) - tol)
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="CZ-NM 10-Member Global Coupled Ensemble Runner")
    parser.add_argument("--members", type=int, default=10, help="Total number of ensemble members incl. control (default: 10)")
    parser.add_argument("--days", type=float, default=120.0, help="Forecast length in days for perturbed members (default: 120.0)")
    parser.add_argument("--control_days", "--control-days", type=float, default=None, help="Optional separate forecast length for mem_000 control (e.g. 180.0)")
    parser.add_argument("--dt", type=float, default=120.0, help="Dynamical timestep in seconds (default: 120.0)")
    parser.add_argument("--phys_dt", "--phys-dt", type=float, default=600.0, help="Column physics interval in seconds (default: 600.0)")
    parser.add_argument("--rad_dt", type=float, default=1800.0, help="Radiation interval in seconds (default: 1800.0)")
    parser.add_argument("--out_hours", "--out-hours", type=float, default=12.0, help="Fixed NetCDF output frequency in hours when --out_schedule fixed (default: 12.0)")
    parser.add_argument("--out_schedule", "--out-schedule", type=str, default="adaptive", choices=["adaptive", "fixed"], help="Output cadence: adaptive (3h<=7d, 6h 7-14d, 12h>14d) or fixed (default: adaptive)")
    parser.add_argument("--init_analysis", "--init-analysis", type=str, default="output/initial_analysis.npz", help="Initial analysis NPZ path")
    _def_global_out = default_global_out_dir()
    parser.add_argument("--nc_dir", type=str, default=None, help=f"Ensemble output directory (default: {_def_global_out}/ens_<date>)")
    parser.add_argument("--seed", type=int, default=1000, help="Base random seed; member m uses seed + m (default: 1000)")
    parser.add_argument("--ic_perturb", "--ic-perturb", type=float, default=1.0, help="IC perturbation scale for perturbed members (default: 1.0)")
    parser.add_argument("--sppt_std", "--sppt-std", type=float, default=0.25, help="SPPT std dev for perturbed members (default: 0.25)")
    parser.add_argument("--sppt_tau_hours", "--sppt-tau-hours", type=float, default=12.0, help="SPPT correlation timescale in hours (default: 12.0)")
    parser.add_argument("--sppt_lcorr_km", "--sppt-lcorr-km", type=float, default=700.0, help="SPPT spatial correlation length in km (default: 700.0)")
    parser.add_argument("--member_ids", "--member-ids", type=str, default=None, help="Optional comma-separated member indices to run (e.g. 0,1,2)")
    parser.add_argument("--resume", action="store_true", help="Skip members whose NetCDF file already reached target days")
    parser.add_argument("--no_ocean", "--no-ocean", action="store_true", help="Disable 3D ocean model (use slab ocean)")
    parser.add_argument("--skip_stats", "--skip-stats", action="store_true", help="Do not run tools/ensemble_stats.py after completion")
    parser.add_argument("--skip_plots", "--skip-plots", action="store_true", help="Do not run tools/ensemble_plots.py after completion")
    parser.add_argument("--climo", type=str, default="output/era5_climo_1991_2020.npz", help="ERA5 1991-2020 climatology NPZ for anomaly plots")
    parser.add_argument("--vert_profile", "--vert-profile", type=str, default=None, choices=["default", "s2s"], help="Optional hybrid vertical level profile override (default: auto -> 's2s' for C160)")
    parser.add_argument("--dry_run", "--dry-run", action="store_true", help="Print planned member commands without executing")
    args = parser.parse_args()

    init_path = args.init_analysis if (args.init_analysis and os.path.exists(args.init_analysis)) else None
    date_tag = detect_analysis_date(init_path)
    ens_dir = args.nc_dir or os.path.join(_def_global_out, f"ens_{date_tag}")
    os.makedirs(ens_dir, exist_ok=True)

    ctrl_days = float(args.control_days) if args.control_days is not None else float(args.days)
    if args.member_ids:
        member_list = [int(x.strip()) for x in args.member_ids.split(",") if x.strip()]
    else:
        member_list = list(range(args.members))

    print("=" * 80)
    print("       CZ-NM GLOBAL COUPLED ENSEMBLE PREDICTION SYSTEM (C160 L90)")
    print("=" * 80)
    print(f"  Analysis:        {init_path or 'Climatological cold start'} (tag: {date_tag})")
    print(f"  Ensemble Dir:    {ens_dir}")
    print(f"  Members to run:  {member_list} (total configured: {args.members})")
    print(f"  Duration:        mem_000={ctrl_days:.1f}d, perturbed={args.days:.1f}d | out_schedule={args.out_schedule} (fixed={args.out_hours:.1f}h)")
    print(f"  Perturbations:   ic_perturb={args.ic_perturb:.2f}, sppt_std={args.sppt_std:.2f} (tau={args.sppt_tau_hours:.1f}h, L={args.sppt_lcorr_km:.0f}km)")
    print("=" * 80)

    t_ens_start = time.perf_counter()
    completed = 0

    for m_idx, m in enumerate(member_list):
        is_control = (m == 0)
        m_days = ctrl_days if is_control else float(args.days)
        nc_name = f"mem_{m:03d}.nc"
        nc_path = os.path.join(ens_dir, nc_name)
        log_path = os.path.join(ens_dir, f"mem_{m:03d}.log")

        if args.resume and is_member_complete(nc_path, m_days, args.out_hours, args.out_schedule):
            print(f"[SKIP] Member {m:03d} already complete at {nc_path}")
            completed += 1
            continue

        cmd = [
            sys.executable, "-u", "run_3d_seasonal.py",
            "--days", f"{m_days}",
            "--dt", f"{args.dt}",
            "--phys_dt", f"{args.phys_dt}",
            "--rad_dt", f"{args.rad_dt}",
            "--out_hours", f"{args.out_hours}",
            "--out_schedule", args.out_schedule,
            "--nc_dir", ens_dir,
            "--nc_file", nc_name,
            "--seed", f"{args.seed + m}",
            "--ic_perturb", "0.0" if is_control else f"{args.ic_perturb}",
            "--sppt_std", "0.0" if is_control else f"{args.sppt_std}",
            "--sppt_tau_hours", f"{args.sppt_tau_hours}",
            "--sppt_lcorr_km", f"{args.sppt_lcorr_km}",
            "--no_plots",
            "--skip_teleconnections",
        ]
        if args.vert_profile is not None:
            cmd.extend(["--vert_profile", args.vert_profile])
        if init_path:
            cmd.extend(["--init_analysis", init_path])
        if args.no_ocean:
            cmd.append("--no_ocean")
        if not is_control:
            cmd.append("--no_wrfweb")

        role = "CONTROL (unperturbed)" if is_control else f"PERTURBED (seed={args.seed + m})"
        print(f"\n[{m_idx + 1}/{len(member_list)}] Starting Member {m:03d} [{role}] -> {nc_path}")
        print(f"  Command: {' '.join(cmd)}")

        if args.dry_run:
            continue

        t_m0 = time.perf_counter()
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                log_f.write(line)
                if line.startswith("Step ") or line.startswith("  Perturbed IC") or line.startswith("SPPT") or "Completed" in line:
                    print(f"  [mem_{m:03d}] {line.rstrip()}")
            ret = proc.wait()

        dt_m = time.perf_counter() - t_m0
        if ret != 0:
            print(f"ERROR: Member {m:03d} failed with exit code {ret}. See {log_path}")
            sys.exit(ret)

        completed += 1
        elapsed_all = time.perf_counter() - t_ens_start
        remaining = len(member_list) - (m_idx + 1)
        eta_min = (elapsed_all / max(m_idx + 1, 1)) * remaining / 60.0
        print(f"  [DONE] Member {m:03d} finished in {dt_m / 60.0:.2f} min | Est. remaining: {eta_min:.1f} min")

    if not args.dry_run and not args.skip_stats and completed > 1:
        print("\nRunning ensemble post-processing (tools/ensemble_stats.py)...")
        map_day = min(7.0, float(args.days))
        stats_cmd = [
            sys.executable, "tools/ensemble_stats.py",
            "--ens_dir", ens_dir,
            "--map_day", f"{map_day}",
        ]
        subprocess.run(stats_cmd, check=True)
        if not args.skip_plots:
            if os.path.exists(args.climo):
                print("\nGenerating TropicalTidbits-style ensemble anomaly & probability maps (tools/ensemble_plots.py)...")
                plot_cmd = [
                    sys.executable, "tools/ensemble_plots.py",
                    "--ens_dir", ens_dir,
                    "--climo", args.climo,
                    "--region", "all",
                ]
                subprocess.run(plot_cmd, check=True)
            else:
                print(f"\nNote: {args.climo} not found; skipping anomaly plots. Run tools/build_era5_climo.py first.")

    print("\n================================================================================")
    print(f"Ensemble run complete ({completed}/{len(member_list)} members) in {(time.perf_counter() - t_ens_start) / 60.0:.2f} min")
    print("================================================================================")


if __name__ == "__main__":
    main()
