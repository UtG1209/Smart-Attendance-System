# Smart attendance

A camera recognises people it has been shown before and puts their name, roll number and a confidence score next to their face.

## How it works

```mermaid
flowchart LR
  subgraph Enrol["Enrol a person once"]
    Photos["Take 75 photos"] --> Numbers["Turn each face<br/>into 128 numbers"]
    Numbers --> Train["Train a classifier<br/>SVM"]
  end
  subgraph Live["Recognise"]
    Camera["Camera"] --> Find["Find the faces"]
    Find --> Describe["Turn each face<br/>into 128 numbers"]
    Describe --> Match["Match"]
    Match --> Show["Name, roll number<br/>and confidence"]
  end
  Train --> Match
```

Most of the work is done by ready-made networks: one finds faces, and OpenFace describes each face as 128 numbers. Only the last step is trained here, so adding a person takes minutes.

## Run it

Run the scripts in order:

| Script | What it does |
| --- | --- |
| `1_datasetCreation.py` | Asks for a name and roll number, then takes 75 photos |
| `2_preprocessingEmbeddings.py` | Turns every photo into 128 numbers |
| `3_trainingFaceML.py` | Trains the classifier on them |
| `4_recognizingPerson.py` | Recognises faces live and shows the name |
| `5_recognizingPersonwithCSVDatabase.py` | The same, with the roll number from `student.csv` |

```bash
pip install opencv-python imutils numpy scikit-learn
mkdir -p dataset output model
```

These files are not included and need to be downloaded:

- `haarcascade_frontalface_default.xml` (from OpenCV)
- `openface_nn4.small2.v1.t7` (from OpenFace)
- `model/deploy.prototxt` and `model/res10_300x300_ssd_iter_140000.caffemodel` (OpenCV's face detector)

## Limits

- It shows who is there, but does not save an attendance list yet.
- It always picks the closest known person, so a stranger gets someone's name with a low confidence.
- Script 5 imports `Iterable` from `collections`, which Python 3.10 removed. Use Python 3.9, or change it to `collections.abc`.
