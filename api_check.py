import requests

# Base URL for the API
BASE_URL = "https://api.mosquitoalert.com/v1/observations/"

def call_api():
    """
    Basic function to call the Mosquito Alert API and get the first observation.
    """
    try:
        # Define query parameters to limit results to 5 rows
        params = {
            "limit": 5  # Adjust this parameter if your API uses a different name (e.g., 'page_size')
        }

        # Optionally, if your endpoint requires authentication, add headers with your bearer token:
        # headers = {"Authorization": "Bearer YOUR_TOKEN_HERE"}
        # response = requests.get(url, params=params, headers=headers)

        # Make the GET request
        response = requests.get(BASE_URL, params=params)
        
        # Check if the response is successful
        if response.status_code == 200:
            print("API call successful!")
            data = response.json()  # Parse the JSON response
            
            # Check if there are any observations
            if data and isinstance(data, list) and len(data) > 0:
                print("First Observation:")
                print(data[0])  # Print the first observation
            else:
                print("No observations found in the response.")
        else:
            print(f"API call failed with status code: {response.status_code}")
            print("Response:", response.text)
    except requests.exceptions.RequestException as e:
        print(f"Error during API call: {e}")

if __name__ == "__main__":
    call_api()
