# AksharBuddy IndicBART V5.1 Epoch 1

Experimental integration kit for [sanika-py/AksharBuddy](https://github.com/sanika-py/AksharBuddy). English, Hindi and Marathi. For internal review. This is a companion repository for the existing Flask backend. Flutter, OCR, authentication and the installed V2 directory stay unchanged.

## 1. Assemble the model

Open [the build notebook in Google Colab](https://colab.research.google.com/github/sanika-py/IndicBART/blob/main/AksharBuddy_V51_Build.ipynb) and choose **Runtime → Run all** once with the Google account containing the checkpoint. It downloads a pinned revision of this repository and only needs a CPU. It searches MyDrive/AksharBuddy/IndicBART/V5_1 for the accepted V5.1 Epoch 1 export with V5 Epoch 8 as parent. It verifies the exact model SHA-256 against the Cell 7 evaluation, checks tokenizer, configuration and split files against checkpoint_sha256.json, and writes a new private ZIP under MyDrive/AksharBuddy/Implementation. Download this ZIP from Drive and extract it alongside your application. Avoid extracting over your existing files. The ZIP contains model weights, data and code.

Already have the original timestamped Drive folder locally? From a fresh source copy with Python 3.11 or newer run the following instead.

    python checkpoint.py "D:\Backups\your-export-folder" "D:\Exports\AksharBuddy-full.zip"

The input folder must contain checkpoint/ and checkpoint_sha256.json. Output must be a new file outside this repository. No training or Hugging Face download occurs. An error means the archive must not be used. Allow several GB of free storage for temporary copies.

## 2. Connect to the existing app on Windows

Use the existing backend virtual environment and its requirements, including PyTorch, SentencePiece and the cached sentence-transformers/paraphrase-multilingual-mpnet-base-v2 validator. Keep .env and credentials in the app only. Run PowerShell inside the **assembled** AksharBuddy-IndicBART directory. Adjust the first path to your checkout.

    $backend = "D:\Projects\AksharBuddy\AksharBuddy\backend"
    $py = Join-Path $backend ".venv\Scripts\python.exe"
    & $py checkpoint.py
    & $py -m unittest discover -s tests -v
    & $py launch.py $backend --check

The final command calls both POST /simplify and POST /api/simplify-text for all three languages using Flask's test client. Check the returned text, fallback reasons and model_version 5.1. A 200 response alone cannot establish quality. If all results are unchanged, inspect the validator/cache before testing with users. The app's structured-document wrapper may report its legacy default version. Check plain text first.

Stop the existing backend on port 5000. Start this process in its place.

    & $py launch.py $backend

For a phone on the same trusted private Wi-Fi use the laptop's private LAN address as the bind address and the same address in Flutter's backend URL, for example:

    & $py launch.py $backend --host 192.168.1.20 --port 5000

Only bind to an address assigned to your laptop. Keep this development server off public networks. To roll back, stop this process and start the original backend normally. No app files are patched. The launcher sets the process-local services.text_simplifier singleton before requests. It depends on the current internal backend interface. Recheck after app updates.

## 3. Repository map

- checkpoint.py assembles the release and verifies installed weights. Only the evaluated Safetensors file is accepted.
- launch.py loads local MBartForConditionalGeneration with AlbertTokenizer. It appends EOS and the language ID directly with no V2 task prefix. It uses beam width 4 with three returned candidates. Overlength segments follow the application's segmentation and fallback logic.
- guards.py contains Cell 7 checks and a written-quantity check alongside the backend's MPNet and readability validation. This integration is a new combination. No archived score measures its end-to-end quality.
- data/catalog.csv records SHA-256 and row counts. base/ contains V5 and corrective/ contains V5.1. experimental/ contains V5.2 and V5.3. legacy/ preserves four earlier versions. checkpoint_splits/ is added from the original export, including any replay. Never concatenate versioned files as independent training rows. Keep held-out and historical test rows separate.
- research/colab holds historical experiments, some requiring earlier notebook state. research/evaluation preserves diagnostics, original result ZIPs and regression review. These files are never imported by the server.
- tests/ runs offline with the Python standard library. The packaging test uses temporary fixture bytes. It does not test actual GPU inference.

## Evidence and limitations

V5.2 and V5.3 were rejected. On 500 V5.3 validation examples, V5.1 copied 99 and V5.3 epoch 2 copied 110. V5.3 did not run the untouched test comparison. On the separate 120-case Cell 7 challenge, the strict Cell 6 reranker returned all originals. It is archived only. Beam 4 alone copied 59/120. Neither statistic predicts performance on live OCR. The original Colab run used Transformers 4.57.3. The app may use another version. Run the live check before use. Treat names, dates, negation, roles and quantities as manual-review priorities. Always allow access to original text.

## Data handling

Keep assembled model archives, Drive exports and credentials private. See [data attribution](data/README.md). Dataset versions overlap and some examples are synthetic or automatically adapted. Retain source, attribution and licence columns. Check redistribution rights for each dataset and the original model before release. No new blanket licence is granted. Never upload patient, student or private OCR documents into the repository.
