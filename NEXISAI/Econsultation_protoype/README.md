# Econsultation_protoype
step:1 download the zip file of econsultation prototype.
step:2 extract the file.
step:3 open that extracted folder in vs code.
step:4 run terminal and paste these commands.
commands: pip install -r requirements.txt
python -m nltk.downloader vader_lexicon
uvicorn backend.app:app --reload
step:5 then you will see a clickable link in your terminal like this "http://127.0.0.1:8000" click on it while holding control and the dashboard will open.
step:6 then upload the mca dataset csv file that i provided.
step:7 then choose the file and upload it and after that click run analysis.
