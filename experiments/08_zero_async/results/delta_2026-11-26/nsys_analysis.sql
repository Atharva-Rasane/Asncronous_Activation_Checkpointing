-- Analysis of the Nsight trace from job 24478324 (zero3+prefetch2, sync then async, 2 warmup + 5 timed steps).
-- The .nsys-rep (7 MB) is not in git; it stays on Delta in experiments/08_zero_async/runs/. To reproduce:
--   nsys export --type sqlite -o nsys_24478324.sqlite nsys_24478324.nsys-rep
--   sqlite3 -header -column nsys_24478324.sqlite < nsys_analysis.sql
-- GPU 0 streams: 7 = compute (incl. reduce-scatter), 27 = all-gather (NCCL), 31 = async recovery (async only).
-- Phases: sync ran ~22.0-23.8 s, async ~43.8-45.6 s after the first kernel; 30 s splits them.

-- 1. All-gather kernel durations, sync vs async phase
WITH t0 AS (SELECT MIN(start) m FROM CUPTI_ACTIVITY_KIND_KERNEL),
kk AS (SELECT k.*, s.value name, CASE WHEN (k.start-t0.m)/1e6 < 30000 THEN 'sync' ELSE 'async' END phase
       FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName, t0
       WHERE k.deviceId=0 AND (k.start-t0.m)/1e6 > 21500)
SELECT phase, SUBSTR(name,1,45) kernel, COUNT(*) n, ROUND(AVG(end-start)/1e3,1) avg_us, ROUND(SUM(end-start)/1e6,1) total_ms
FROM kk WHERE streamId=27 GROUP BY 1,2 ORDER BY 2,1 DESC;

-- 2. How much all-gather time ran concurrently with recovery-stream (recompute) kernels, async phase
WITH t0 AS (SELECT MIN(start) m FROM CUPTI_ACTIVITY_KIND_KERNEL),
nc AS (SELECT k.start s, k.end e FROM CUPTI_ACTIVITY_KIND_KERNEL k, t0 WHERE deviceId=0 AND streamId=27 AND (k.start-t0.m)/1e6 > 43700),
rc AS (SELECT k.start s, k.end e FROM CUPTI_ACTIVITY_KIND_KERNEL k WHERE deviceId=0 AND streamId=31)
SELECT 'all-gather ms overlapped by recovery kernels' what, ROUND(SUM(MIN(nc.e,rc.e)-MAX(nc.s,rc.s))/1e6,1) ms FROM nc JOIN rc ON rc.s<nc.e AND rc.e>nc.s
UNION ALL SELECT 'all-gather ms total (async phase)', ROUND((SELECT SUM(e-s) FROM nc)/1e6,1)
UNION ALL SELECT 'recovery kernel ms total', ROUND((SELECT SUM(e-s) FROM rc)/1e6,1);
