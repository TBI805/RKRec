# RKRec

The code for our paper: _Explicit Lag-Wise Influence Modeling via Rational Kernel Mixer for Sequential Recommendation_ (AAAI 2027 Main Technical Track).

---

## Datasets

Six datasets were used to test RKRec:

- **Amazon** (rating-only):
  - Beauty
  - Sports & Outdoors
  - Video Games
  - Toys & Games
- **Yelp**
- **MovieLens-1M**

### Getting the Data

Put the `.inter` files under the `dataset/` folder (e.g. `dataset/beauty/`, `dataset/yelp/`). These are RecBole's official preprocessed datasets. Grab them from:

- GitHub: [RUCAIBox/RecDatasets](https://github.com/RUCAIBox/RecDatasets)
- Google Drive: [link](https://drive.google.com/drive/folders/1so0lckI6N6_niVEYaBu-LIcpOdZf99kj?usp=sharing)
- Baidu Wangpan: [link](https://pan.baidu.com/s/1p51sWMgVFbAaHQmL4aD_-g) (code: `e272`)

---

## Running RKRec

```bash
python run_recbole.py --model=RKRec --dataset=<dataset_name>
```

### Examples

```bash
# Beauty
python run_recbole.py --model=RKRec --dataset=beauty

# With custom settings
python run_recbole.py --model=RKRec --dataset=beauty --learning_rate=0.001 --kernel_size=50
```

## Settings

Default config lives in [RKRec.yaml](recbole/properties/model/RKRec.yaml).

Best per-dataset values for `kernel_size` and `cl_weight` (from the same file):

| Dataset | `kernel_size` | `cl_weight` | Run command |
|---|---|---|---|
| **Beauty** | `25` | `0.4` | `python run_recbole.py --model=RKRec --dataset=beauty --kernel_size=25 --cl_weight=0.4` |
| **Sports** | `5` | `0.1` | `python run_recbole.py --model=RKRec --dataset=sports --kernel_size=5 --cl_weight=0.1` |
| **Video** | `50` | `0.2` | `python run_recbole.py --model=RKRec --dataset=video --kernel_size=50 --cl_weight=0.2 --cl_temperature=0.4` |
| **Toys** | `25` | `0.1` | `python run_recbole.py --model=RKRec --dataset=toys --kernel_size=25 --cl_weight=0.1` |
| **Yelp** | `100` | `0.3` | `python run_recbole.py --model=RKRec --dataset=yelp --kernel_size=100 --cl_weight=0.3` |
| **ML-1M** | `200` | `0.3` | `python run_recbole.py --model=RKRec --dataset=ml-1m --kernel_size=200 --cl_weight=0.3` |
