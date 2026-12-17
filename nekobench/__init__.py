"""
nekobench: time and memory benchmarks of Neko runs on any cluster.

Modules, in the order a benchmark uses them:
 config   read and check the configuration
 case     derive the short test case of each variant from the base case
 probes   probe points on horizontal planes
 scripts  job script, rank wrapper and prepare scripts
 make     write the benchmark folder
 submit   build executable and meshes, submit the jobs
 analyse  tables of time and memory
 cost     estimate time, memory and disk of a full run
 cli      the nekobench command
"""
__version__ = "0.1.0"
