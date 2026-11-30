import requests

url = "http://127.0.0.1:5000/predict"
image_path = "images/image5.jpg"  # replace with a real test image

with open(image_path, "rb") as img:
    files = {"file": img}
    response = requests.post(url, files=files)

print("Status:", response.status_code)
print("Response:", response.json())
