from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load trained model
model = load_model("brain_tum_model.keras")

# Upload folder
UPLOAD_FOLDER = "static/uploads"

# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Class labels
classes = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor"
]


@app.route('/', methods=['GET', 'POST'])
def index():

    if request.method == 'GET':
        return render_template('index.html')

    elif request.method == 'POST':

        # Get uploaded image
        file = request.files['img']

        # Save image
        file_path = os.path.join(
            UPLOAD_FOLDER,
            file.filename
        )

        file.save(file_path)

        # Load image
        img = image.load_img(
            file_path,
            target_size=(150, 150)
        )

        # Convert image to array
        img_array = image.img_to_array(img)

        # Expand dimensions
        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # Normalize image
        img_array = img_array / 255.0

        # Prediction
        prediction = model.predict(img_array)

        # Get predicted class
        predicted_index = np.argmax(prediction)

        result = classes[predicted_index]

        # Confidence score
        confidence = round(
            np.max(prediction) * 100,
            2
        )

        return render_template(
            'result.html',
            result=result,
            confidence=confidence,
            image=file_path
        )

    return render_template('index.html')


# if __name__ == "__main__":
#     app.run(debug=True)

