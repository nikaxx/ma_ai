import requests
import os
from bs4 import BeautifulSoup

# Base URL for the dataset
DATASET_URL = "path to_your_dataset/samples.html"

# Path to the downloaded HTML file
HTML_FILE = "path to_your_dataset/samples.html"

# Default output folder for images
OUTPUT_FOLDER = "path to_your_dataset/images/"

def fetch_dataset(url, output_file):
    """
    Fetch the dataset from the given URL and save it to a local file.

    Args:
        url (str): The URL of the dataset to fetch.
        output_file (str): The path to save the downloaded dataset.

    Returns:
        bool: True if the dataset was successfully downloaded, False otherwise.
    """
    try:
        print(f"Fetching dataset from {url}...")
        response = requests.get(url)
        
        # Check if the response is successful
        if response.status_code == 200:
            with open(output_file, "wb") as file:
                file.write(response.content)
            print(f"Dataset successfully downloaded and saved to {output_file}")
            return True
        else:
            print(f"Failed to fetch dataset. Status code: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"Error during dataset fetch: {e}")
        return False

def parse_html_and_download_images(html_file, output_folder=OUTPUT_FOLDER):
    """
    Parse the HTML file to extract image URLs and labels, and download the images.

    Args:
        html_file (str): Path to the HTML file.
        output_folder (str): Path to the folder where images will be saved.

    Returns:
        list: A list of dictionaries containing image URLs and labels.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    with open(html_file, "r", encoding="utf-8") as file:
        soup = BeautifulSoup(file, "html.parser")

    dataset = []
    for img_tag in soup.find_all("img"):
        img_url = img_tag.get("src")  # Extract the image URL
        label = img_tag.get("alt")  # Extract the label (if available in the 'alt' attribute)

        if img_url:
            # Download the image
            image_name = os.path.basename(img_url)
            image_path = os.path.join(output_folder, image_name)
            download_image(img_url, image_path)

            # Add the image and label to the dataset
            dataset.append({"image": image_path, "label": label})

    return dataset

def download_image(url, output_path):
    """
    Download an image from a URL and save it to the specified path.

    Args:
        url (str): The URL of the image.
        output_path (str): The path to save the downloaded image.
    """
    try:
        print(f"Downloading image: {url}")
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(output_path, "wb") as file:
                for chunk in response.iter_content(1024):
                    file.write(chunk)
            print(f"Image saved to {output_path}")
        else:
            print(f"Failed to download image: {url} (Status code: {response.status_code})")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading image: {e}")

def main():
    # Fetch the dataset
    success = fetch_dataset(DATASET_URL, HTML_FILE)

    # If successful, parse the HTML and download images
    if success:
        dataset = parse_html_and_download_images(HTML_FILE, OUTPUT_FOLDER)
        print("Dataset Summary:")
        for item in dataset:
            print(f"Image: {item['image']}, Label: {item['label']}")
    else:
        print("Failed to fetch the dataset. Please check the URL or your internet connection.")

if __name__ == "__main__":
    main()