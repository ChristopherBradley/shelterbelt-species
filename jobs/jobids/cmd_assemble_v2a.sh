for p in ARBO/7578f778 ARBO/47bcb1be ARBO/395f09b7 ARBO/7b91fc79 BELC/541e0de2 WODN/270b35fb WODN/dbee3e21 MJRA/467a37df MJRA/77144058 MJRA/bde194bc; do python -u -m treespec.assemble ${p%/*} ${p#*/} --v2; done
ls -la /scratch/xe2/cb8590/tree-species-full-nora/features/ts2_*.npz
