import requests
import os

# Base URL for the dataset
DATASET_URL = "path to_your_dataset/samples.html"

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

def main():
    # Define the output file path
    output_file = "path/to/your_dataset/output.html"

    # Fetch the dataset
    success = fetch_dataset(DATASET_URL, output_file)

    # If successful, notify the user
    if success:
        print("You can now process the dataset as needed.")
    else:
        print("Failed to fetch the dataset. Please check the URL or your internet connection.")

if __name__ == "__main__":
    main()