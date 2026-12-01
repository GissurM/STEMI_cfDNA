The scripts in this directory are the ones needed to prepare Nanopore generated data for meth_atlas and then run statistical comparison between samples utilizing the meth_atlas output. 

First run bed_to_450k_array.py, the output of that script should be compatible with the deconvolve.py script from MethAtlas https://github.com/nloyfer/meth_atlas.
The output from that was then used for the statistics script. 

Dependencies: 
