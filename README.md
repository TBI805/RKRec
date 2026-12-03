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

Put the `.inter` files under the `dataset/` folder (e.g. `dataset/amazon-beauty-rating/`, `dataset/yelp/`). These are RecBole's official preprocessed datasets. Grab them from:

- GitHub: [RUCAIBox/RecDatasets](https://github.com/RUCAIBox/RecDatasets)
- Google Drive: [link](https://drive.google.com/drive/folders/1so0lckI6N6_niVEYaBu-LIcpOdZf99kj?usp=sharing)
- Baidu Wangpan: [link](https://pan.baidu.com/s/1p51sWMgVFbAaHQmL4aD_-g) (code: `e272`)


## Dataset Statistics

Dataset statistics after 5-core preprocessing (Sports = Sports & Outdoors; Games = Video Games; Toys = Toys & Games).

| Metric | Beauty | Sports | Games | Toys | Yelp | ML-1M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#Users** | 22,364 | 35,599 | 24,304 | 19,413 | 30,450 | 6,040 |
| **#Items** | 12,102 | 18,358 | 10,673 | 11,925 | 20,039 | 3,416 |
| **#Inter** | 198,502 | 296,337 | 231,780 | 167,597 | 316,541 | 999,611 |
| **Sparsity (%)** | 99.9 | 100.0 | 99.9 | 99.9 | 99.9 | 95.2 |
| **Avg. Length** | 8.88 | 8.32 | 9.54 | 8.63 | 10.40 | 165.5 |

---

## Running RKRec

```bash
python run_recbole.py --model=RKRec --dataset=<dataset_name>
```

### Examples

```bash
# Beauty
python run_recbole.py --model=RKRec --dataset=amazon-beauty-rating

# With custom settings
python run_recbole.py --model=RKRec --dataset=amazon-beauty-rating --learning_rate=0.001 --kernel_size=50
```

## Settings

The default config lives in [RKRec.yaml](recbole/properties/model/RKRec.yaml).

The code of RKRec is in [rkrec.py](recbole/model/sequential_recommender/rkrec.py)

Best per-dataset values for `kernel_size` and `cl_weight` (from the same file):

| Dataset | `kernel_size` | `cl_weight` | Run command |
|---|---|---|---|
| **Beauty** | `25` | `0.4` | `python run_recbole.py --model=RKRec --dataset=amazon-beauty-rating --kernel_size=25 --cl_weight=0.4` |
| **Sports** | `5` | `0.1` | `python run_recbole.py --model=RKRec --dataset=amazon-sports-rating --kernel_size=5 --cl_weight=0.1` |
| **Video** | `50` | `0.2` | `python run_recbole.py --model=RKRec --dataset=amazon-video-rating --kernel_size=50 --cl_weight=0.2 --cl_temperature=0.4` |
| **Toys** | `25` | `0.1` | `python run_recbole.py --model=RKRec --dataset=amazon-toys-rating --kernel_size=25 --cl_weight=0.1` |
| **Yelp** | `100` | `0.3` | `python run_recbole.py --model=RKRec --dataset=yelp --kernel_size=100 --cl_weight=0.3` |
| **ML-1M** | `200` | `0.3` | `python run_recbole.py --model=RKRec --dataset=ml-1m --kernel_size=200 --cl_weight=0.3` |

## Acknowledgments

This implementation is based on the [RecBole](https://github.com/RUCAIBox/RecBole) recommendation library. We appreciate their outstanding work.
