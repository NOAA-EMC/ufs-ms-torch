#!/bin/bash
# Make a ufs_model run folder from a case folder fetched with scripts/case.py.
#
#   ufs-fortran/setup_run.sh CASE RUN SRC [HOURS [OUTPUT_HOURS]]
#
# CASE is the fetched case, RUN the new run folder, SRC the source tree of build.sh, HOURS the forecast length
# (default 1), OUTPUT_HOURS the history interval in whole hours (default HOURS: one history file at the end).
# The case files are linked, not copied.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '4,8p' "$0"; exit 2; }
case_dir=$(cd "$1" && pwd); run=$2; src=$(cd "$3" && pwd); hours=${4:-1}; every=${5:-$hours}
[ $((hours % every)) -eq 0 ] || { echo "OUTPUT_HOURS must divide HOURS" >&2; exit 2; }
mkdir "$run"; cd "$run"

for f in "$case_dir"/*; do ln -s "$f" .; done
# The model reads the RRTMGP tables from the run folder; the reordered shortwave cloud table under the plain name.
for f in "$case_dir"/rrtmgp/*; do
  name=$(basename "$f"); ln -s "$f" "${name/-reordered-sw/-sw}"
done
ln -s "$src/tests/parm/fd_ufs.yaml" .
# The aerosol climatology setup requires all twelve months (scripts/case.py fetch --all-aerosol-months).
for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  [ -e "aeroclim.m$m.nc" ] || { echo "missing aeroclim.m$m.nc: fetch the case with --all-aerosol-months" >&2; exit 1; }
done

# The case namelist with the heating-rate outputs that the RRTMGP setup requires (they do not change the
# forecast). It keeps one block per rank: the Noah-MP canopy exchange needs all columns of the rank in one call.
rm input.nml
sed -e 's/^\( *swhtr *=\).*/\1 .true./' -e 's/^\( *lwhtr *=\).*/\1 .true./' "$case_dir/input.nml" > input.nml

ic=$(sed -n "s/^ *ic_filename *= *'\(.*\)'.*/\1/p" input.nml)
start=$(sed -n "s/^ *config_start_time *= *'\(.*\)'.*/\1/p" namelist.atmosphere)
dt=$(sed -n 's/^ *config_dt *= *\([0-9.]*\).*/\1/p' namelist.atmosphere)
read -r year month day hour < <(echo "$start" | sed 's/[-_:]/ /g' | awk '{print $1, $2, $3, $4}')

cat > model_configure <<EOT
start_year:              $year
start_month:             $month
start_day:               $day
start_hour:              $hour
start_minute:            0
start_second:            0
nhours_fcst:             $hours
fhrot:                   0
dt_atmos:                ${dt%.*}
restart_interval:        0
restart_fh:
output_fh:               $(seq "$every" "$every" "$hours" | paste -sd ' ' -)
quilting:                .false.
quilting_restart:        .false.
itasks:                  1
output_history:          .false.
EOT
cat > ufs.configure <<'EOT'
logKindFlag:            ESMF_LOGKIND_MULTI
globalResourceControl:  true
EARTH_component_list: ATM
EARTH_attributes::
  Verbosity = 0
::
ATM_model:                      mpas
ATM_petlist_bounds:             0 0
ATM_omp_num_threads:            1
ATM_attributes::
  Verbosity = 0
  Diagnostic = 0
::
runSeq::
  ATM
::
EOT
printf 'ufs-mpas\n%s %s %s %s 0 0\n\n' "$year" "$month" "$day" "$hour" > diag_table
cat > streams.atmosphere <<EOT
<streams>
<immutable_stream name="input" type="input" filename_template="$ic" input_interval="initial_only"/>
<stream name="output" type="output" filename_template="history.\$Y-\$M-\$D_\$h.\$m.\$s.nc"
        clobber_mode="replace_files" output_interval="${every}:00:00">
    <file name="stream_list.atmosphere.output"/>
</stream>
<stream name="diagnostics" type="output" filename_template="diag.\$Y-\$M-\$D_\$h.\$m.\$s.nc"
        clobber_mode="replace_files" output_interval="${every}:00:00">
    <file name="stream_list.atmosphere.diagnostics"/>
</stream>
<immutable_stream name="ugwp_oro_data_in" type="input" filename_template="$ic" input_interval="initial_only"
                  packages="ugwp_orog_stream">
    <var name="var2dls"/><var name="conls"/><var name="oa1ls"/><var name="oa2ls"/><var name="oa3ls"/><var name="oa4ls"/>
    <var name="ol1ls"/><var name="ol2ls"/><var name="ol3ls"/><var name="ol4ls"/>
    <var name="var2dss"/><var name="conss"/><var name="oa1ss"/><var name="oa2ss"/><var name="oa3ss"/><var name="oa4ss"/>
    <var name="ol1ss"/><var name="ol2ss"/><var name="ol3ss"/><var name="ol4ss"/>
</immutable_stream>
</streams>
EOT
printf '%s\n' u w rho theta scalars pressure surface_pressure relhum divergence vorticity \
  uReconstructZonal uReconstructMeridional > stream_list.atmosphere.output
printf '%s\n' xtime > stream_list.atmosphere.diagnostics
printf '%s\n' \
  'qv        ,Water vapor mixing ratio                ,kg kg-1   ,0' \
  'qc        ,Cloud water mixing ratio                ,kg kg-1   ,0' \
  'qr        ,Rain water mixing ratio                 ,kg kg-1   ,0' \
  'qi        ,Cloud ice mixing ratio                  ,kg kg-1   ,0' \
  'qs        ,Snow mixing ratio                       ,kg kg-1   ,0' \
  'qg        ,Graupel mixing ratio                    ,kg kg-1   ,0' \
  'ni        ,Cloud ice number concentration          ,kg-1      ,3' \
  'nr        ,Rain number concentration               ,kg-1      ,3' \
  'sgs_tke   ,Subgrid turbulent kinetic energy        ,m2 s-2    ,3' \
  'o3mr      ,Ozone mixing ratio                      ,kg kg-1   ,3' > tracer_table
echo "run folder $run: mpiexec -n 1 ufs_model"
