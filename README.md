##### \# algo-hw11-vllm-prefix-cache

##### Algorithms HW11 - vLLM Prefix Caching Experiment

##### \# Algorithms HW11 — vLLM Prefix Caching 

##### \## 學生資訊 - 姓名：\[陳天豪] - 學號：\[b4401196] - 課程：3468 演算法 1142 

##### \## 實驗環境 - 平台：Google Colab T4 - vLLM 版本：0.5.0 - 模型：Qwen2.5-0.5B-Instruct - prompts 數：100 - max\_tokens：64

##### \## 結果摘要

##### 

##### === Step 3/3: 繪圖比較 ===

##### \[saved] comparison.png

##### 

##### ========== 比較摘要 ==========

##### &#x20; 吞吐 (req/s) 加速:  2.50 倍

##### &#x20; 吞吐 (tok/s) 加速:  2.50 倍

##### &#x20; 總耗時下降:        60.1%  (4.86s -> 1.94s)

##### &#x20; (TTFT 缺失:vLLM V1 engine 在 offline 模式不回傳 per-request metrics)

##### 

##### 對照投影片宣稱「吞吐 +2\~4x、延遲 -30\~50%」，確認觀測到類似量級即達成實驗目標。

##### 

##### 

##### \## 結論 

##### &#x20;

##### 根據實驗結果，啟用 vLLM Prefix Caching 後，系統效能呈現顯著增長。數據顯示，不論是每秒請求數（req/s）還是每秒 Token 產出量（tok/s），吞吐量皆成功加速了 2.50 倍；同時，推論總耗時大幅下降了 60.1%，從原本的 4.86 秒縮短至僅需 1.94 秒。

##### 

##### 這項觀測結果與課本 §11.4 所探討的快取（Caching）與雜湊表（Hash Table）應用高度連結。當多個請求包含相同的 System Prompt 或前綴時，vLLM 藉由雜湊函數將前綴特徵映射，並將已計算的 Key-Value Cache 儲存於記憶體中。當後續相同前綴的請求進來時，系統能以 $O(1)$ 的時間複雜度快速完成查找並直接複用快取，免去重複計算的成本。實驗數據成功驗證了透過優化資料結構與快取機制，能大幅降低延遲並極大化大型語言模型的推論效率。

##### \## 對應作業 - 作業：3468 演算法 HW11 (Ch11) Problem 8(a) 

##### \- 投影片：CLRS 4e Ch11 v4 PPT 第 82 頁 - 實驗指南：本 repo 內 README-11-p76.md

##### https://github.com/Keainnnnn/algo-hw11-vllm-prefix-cache

# vLLM Prefix Caching 體驗實驗

> 對應投影片:\\\*\\\*Chapter 11 / p.76 — A.2 vLLM KV Cache Prefix Hashing\\\*\\\*

## 0\. 實驗目標

驗證投影片裡兩個量化宣稱:

|指標|投影片宣稱|我們要量到|
|-|-|-|
|吞吐|+2\~4×|`throughput\\\_req\\\_per\\\_sec`、`throughput\\\_tok\\\_per\\\_sec`|
|延遲|-30\~50%|`mean TTFT`、`mean E2E latency`|

做法:把同一段 \~800 token 的長前綴(system prompt + 5-shot 範例)接上 100 個不同的後綴問題,**只變動 `enable\\\_prefix\\\_caching=True/False` 兩種設定**,其它都固定,然後比較。

## 1\. 為什麼這樣設計就會看到差距?

* 共用前綴有 **\~800 tokens**,而 vLLM 預設 block size = 16,所以 \~50 個 block 全部可以被 prefix hash 命中。
* `enable\\\_prefix\\\_caching=True` 時,只有第 1 個 prompt 真的算了前綴 forward,後面 99 個 prompt 命中既有 KV block,**前綴部分 forward 為零**。
* `enable\\\_prefix\\\_caching=False` 時,100 個 prompt 各自重新算 800 token 的 prefix forward,純浪費。
* `SamplingParams(temperature=0, ignore\\\_eos=True, max\\\_tokens=64)` 強制兩次跑出同樣的 token 數量,確保「比的是 cache,不是別的」。

## 2\. 環境需求

vLLM **官方不支援原生 Windows**,請從下面三條路擇一:

### 路線 A:Google Colab(最快,有免費 T4)

開新 notebook,跑這幾行:

```python
!pip install -q vllm matplotlib
!git clone https://gist.github.com/yourname/this-repo.git ex || true
%cd ex
!bash run\\\_compare.sh
from IPython.display import Image; Image("comparison.png")
```

> 或者把 `experiment.py` / `plot\\\_results.py` / `run\\\_compare.sh` 直接上傳到 Colab 也可以。

### 路線 B:WSL2 + Ubuntu(本機有 NVIDIA GPU)

```powershell
# 在 PowerShell
wsl --install -d Ubuntu      # 已裝過可跳過
wsl
```

進到 WSL 後:

```bash
sudo apt update \\\&\\\& sudo apt install -y python3-pip
pip install -r requirements.txt
cd alg\\\_ch11\\\_p76\\\_ex
bash run\\\_compare.sh
```

或者直接從 Windows PowerShell 一鍵跑:

```powershell
.\\\\run\\\_compare.ps1
```

### 路線 C:純 Linux 主機

```bash
pip install -r requirements.txt
bash run\\\_compare.sh
```

## 3\. 一鍵跑

```bash
bash run\\\_compare.sh
```

裡頭做三件事:

1. `python experiment.py --mode off --out result\\\_off.json`
2. `python experiment.py --mode on  --out result\\\_on.json`
3. `python plot\\\_results.py` → 產出 `comparison.png` + 印出加速比

## 4\. 預期結果(以 Qwen2.5-0.5B-Instruct + 100 prompts + max\_tokens=64 為例)

終端機尾端會看到類似:

```
========== 比較摘要 ==========
  吞吐 (req/s) 加速:  2.7 倍
  吞吐 (tok/s) 加速:  3.1 倍
  平均 TTFT 下降:     38.4 %
  平均 E2E latency 下降: 41.2 %
```

實際數字會隨 GPU 型號、模型大小、prompt 長度浮動,但**方向**應該很穩定:
吞吐倍增、TTFT 與 E2E latency 雙雙下降。

## 5\. 同學可以再玩什麼?

把 `experiment.py` 開出來改下面這些參數,觀察差距如何變化:

|變因|實驗想法|預期|
|-|-|-|
|縮短 `SHARED\\\_PREFIX` 到 50 tokens|prefix < block\_size,命中率近 0|兩邊差距幾乎消失|
|拉長到 1500 tokens|命中的 block 變多|加速比進一步擴大|
|`--n-prompts 10` vs `1000`|攤提第 1 次 forward 的成本|n 越大、加速比越接近極限|
|`--max-tokens 256`|decode 時間佔比變高|加速比下降(cache 只省 prefill)|
|換成大模型 (e.g. `Qwen2.5-7B-Instruct`)|prefill 計算量更貴|加速比通常變更明顯|

## 6\. 檔案清單

```
alg\\\_ch11\\\_p76\\\_ex/
├── README.md          ← 本檔
├── requirements.txt
├── experiment.py      ← 主腳本(跑單一 mode)
├── plot\\\_results.py    ← 讀 JSON 畫圖、印加速比
├── run\\\_compare.sh     ← Linux/WSL/Colab 一鍵跑
└── run\\\_compare.ps1    ← Windows → WSL 一鍵跑
```

## 7\. 參考

* Kwon et al., **Efficient Memory Management for Large Language Model Serving with PagedAttention**, SOSP 2023
* vLLM 原始碼:[https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)
* vLLM Prefix Caching 文件:[https://docs.vllm.ai/en/latest/features/automatic\_prefix\_caching.html](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)

# \----------------------------------------------------

以下為使用colab 詳細操作步驟：

**你要上傳的檔案**

從這個資料夾：

`.\\\\alg\\\_ch11\\\_p76\\\_ex`

上傳這 5 個檔案到 Colab：

```text
experiment.py
plot\\\_results.py
run\\\_compare.sh
requirements.txt
README.md
```

**Colab 手把手步驟**

1. 打開 Google Colab  
進入：[https://colab.research.google.com](https://colab.research.google.com)
2. 建立新 Notebook  
點「新增筆記本」或「New notebook」。
3. 開啟 GPU  
上方選單點：

   `執行階段` → `變更執行階段類型`

   然後設定：

   ```text
   硬體加速器：GPU
   GPU 類型：T4 如果有就選 T4
   ```

   按「儲存」。

4. 連線執行環境  
右上角按「連線」。  
等它變成綠色勾勾或顯示 RAM / 磁碟用量。
5. 上傳檔案  
左邊側欄點「資料夾圖示」，也就是 Files。  
按「上傳」按鈕，把上面 5 個檔案傳上去。

   上傳後你應該會看到類似：

   ```text
   /content/experiment.py
   /content/plot\\\_results.py
   /content/run\\\_compare.sh
   /content/requirements.txt
   ```

6. 新增第一個程式區塊，安裝套件  
在 Colab 的程式格輸入：

   ```python
   !pip install -q -r requirements.txt
   ```

   然後按左邊播放鍵執行。  
這一步可能會跑幾分鐘。

7. 新增第二個程式區塊，確認 GPU 有開到  
輸入：

   ```python
   !nvidia-smi
   ```

   如果看到 NVIDIA T4 或其他 GPU 資訊，就代表成功。

8. 新增第三個程式區塊，執行實驗  
輸入：

   ```python
   !bash run\\\_compare.sh
   ```

   這會做三件事：

   ```text
   先跑 prefix caching = off
   再跑 prefix caching = on
   最後產生 comparison.png
   ```

9. 新增第四個程式區塊，顯示圖片結果  
輸入：

   ```python
   from IPython.display import Image
   Image("comparison.png")
   ```

10. 看文字結果  
第三個區塊跑完後，最下面應該會看到類似：

    &#x20;   ```text
   ========== 比較摘要 ==========

    ========== 比較摘要 ==========
吞吐 (req/s) 加速:  2.x 倍
吞吐 (tok/s) 加速:  3.x 倍
平均 TTFT 下降:     xx.x %
平均 E2E latency 下降: xx.x %

    ```

    \*\*如果跑太久\*\*

    可以先用小一點的測試版本：

    ```python
!N=10 MT=32 bash run\\\_compare.sh
```

    &#x20;   確認流程成功後，再跑正式版：

    ```python

    !bash run\_compare.sh

    ```

    \*\*常見狀況\*\*

    如果出現沒有 GPU、CUDA、或 vLLM 相關錯誤，先檢查第 3 步有沒有選 GPU。  
如果 Colab 提示要 restart runtime，就重新啟動後，從「安裝套件」那格開始再跑一次。


