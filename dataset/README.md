# dataset/

Not committed to git (see `.gitignore`). Expected layout after `backend/prepare_dataset.py`:

```
dataset/{train,val,test}/{Normal,Cyst,Tumor}/*.{png,jpg,jpeg,dcm}
dataset/split_manifest.json
```

See the root `README.md`, section "Dataset", for sources, licensing checks and the split procedure.
