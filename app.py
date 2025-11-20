
from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import json
from datetime import datetime, date
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# -------------------------------
# 1. Load model and mappings
# -------------------------------
try:
    with open("travel_cost_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("destination_full_mapping.json") as f:
        destination_full_mapping = json.load(f)

    with open("destination_id_mapping.json") as f:
        destination_id_mapping = json.load(f)

    with open("airline_id_mapping.json") as f:
        airline_id_mapping = json.load(f)
except FileNotFoundError as e:
    print(f"CRITICAL ERROR: Could not load mapping file. {e}")
    print("Please make sure all .pkl and .json files are in the same directory.")
    exit()

# -------------------------------
# 2. Static mappings & Configuration
# -------------------------------
start_city_mapping = {"New Delhi": 0, "Mumbai": 1}
package_type_mapping = {"Budget": 0, "Standard": 1, "Deluxe": 2, "Premium": 3, "Luxury": 4}
package_type_options = list(package_type_mapping.keys())

package_type_hotel_rating = {
    "Budget": 3.0, "Standard": 3.5, "Deluxe": 4.0, "Premium": 4.5, "Luxury": 5.0
}

# --- CSV Column Configuration (Matched to your dataset) ---
CSV_COL_PRICE = "Per Person Price"
CSV_COL_DEST_ID = "Destination_ID"
CSV_COL_PKG_ID = "Package_Type_Encoded"

# Global variables for K-Means
kmeans_model = None
scaler = None
df_travel_data = None
id_to_dest_name_map = None
id_to_pkg_type_map = None

def setup_kmeans():
    """
    Trains the K-Means model once when the app starts using updated_travel_data.csv
    """
    global kmeans_model, scaler, df_travel_data, id_to_dest_name_map, id_to_pkg_type_map

    try:
        # Load the dataset
        df = pd.read_csv("updated_travel_data.csv")
        
        # Use the encoded columns directly from your CSV
        features = df[[CSV_COL_PRICE, CSV_COL_DEST_ID, CSV_COL_PKG_ID]]

        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        # Train K-Means (5 clusters)
        kmeans_model = KMeans(n_clusters=5, random_state=42, n_init=10)
        df['cluster'] = kmeans_model.fit_predict(features_scaled)
        
        df_travel_data = df
        
        # Create reverse maps to convert IDs back to Names for the UI
        id_to_dest_name_map = {v: k for k, v in destination_id_mapping.items()}
        id_to_pkg_type_map = {v: k for k, v in package_type_mapping.items()}

        print("✅ K-Means recommendation model trained successfully.")
        
    except FileNotFoundError:
        print("⚠️ CRITICAL: 'updated_travel_data.csv' not found. Recommendations will fail.")
    except KeyError as e:
        print(f"⚠️ CRITICAL: CSV column missing. Looking for {e}. Check your CSV headers.")
    except Exception as e:
        print(f"⚠️ Error during K-Means setup: {e}")

# -------------------------------
# 3. Helper Function for Validation
# -------------------------------

def has_insufficient_data(details_list):
    """
    Checks if any detail is None, 'N/A', 'Not Available', or an empty string.
    """
    for val in details_list:
        if val is None or val.strip() == "" or val == "N/A" or "Not Available" in val:
            return True
    return False

# -------------------------------
# 4. Routes
# -------------------------------

# --- MODIFIED ROUTE: Landing Page (FIXED UndefinedError) ---
@app.route("/")
def home():
    # FIX: Pass default variables expected by 'home.html' 
    today_date_str = date.today().strftime("%Y-%m-%d")
    user_inputs = {
        "Destination": "", "Start City": "", 
        "Package Type": "", "Travel Date": ""
    } 
    
    return render_template("home.html", 
        user_inputs=user_inputs, 
        today_date_str=today_date_str
    )

# --- UPDATED ROUTE: Prediction Page (index.html) ---
@app.route("/index.html", methods=["GET", "POST"])
def predict_page():
    estimated_price = None
    selected_type_packages = []
    other_type_packages = []
    user_inputs = {
        "Destination": "", "Start City": "", "Package Type": "", "Travel Date": ""
    }

    # Dropdown options
    destination_options = list(destination_full_mapping.keys())
    start_city_options = list(start_city_mapping.keys())
    
    today_date_str = date.today().strftime("%Y-%m-%d")

    if request.method == "POST":
        # Get form inputs
        destination = request.form.get("destination")
        start_city = request.form.get("start_city")
        package_type_selected = request.form.get("package_type")
        travel_date = request.form.get("travel_date")

        user_inputs = {
            "Destination": destination, "Start City": start_city,
            "Package Type": package_type_selected, "Travel Date": travel_date
        }

        # --- Prediction Logic ---
        destination_id = destination_id_mapping.get(destination, 0)
        start_city_encoded = start_city_mapping.get(start_city, 0)
        airlines = destination_full_mapping.get(destination, {}).get("Airlines", [])
        airline_combo = "|".join(sorted(airlines)) if airlines else ""
        airline_id = airline_id_mapping.get(airline_combo, 0)
        hotel_rating = package_type_hotel_rating.get(package_type_selected, 3.5)
        
        try:
            d = datetime.strptime(travel_date, "%Y-%m-%d")
            travel_month, travel_day = d.month, d.day
        except:
            travel_month, travel_day = (datetime.now().month, datetime.now().day) # Default to today

        features = pd.DataFrame([{
            "Destination_ID": destination_id,
            "Airline_ID": airline_id,
            "Travel_Month": travel_month,
            "Travel_Day": travel_day,
            "Package_Type_Encoded": package_type_mapping.get(package_type_selected, 0),
            "Start_City_Encoded": start_city_encoded,
            "Hotel_Rating": hotel_rating
        }])

        estimated_price = model.predict(features)[0]

        # --- Retrieve Package Details from JSON ---
        dest_data = destination_full_mapping.get(destination, {})
        pkg_names = dest_data.get("Packages", [])
        pkg_types = dest_data.get("Package_Types", [])
        
        # Helper to safely get list items
        def get_item(key, idx):
            lst = dest_data.get(key, [])
            return lst[idx] if idx < len(lst) else "N/A"

        for idx, pkg_name in enumerate(pkg_names):
            if idx < len(pkg_types):
                current_type = pkg_types[idx]

                # Get all details first
                hotel_val = get_item("Hotels", idx)
                sightseeing_val = get_item("Sightseeing", idx)
                itinerary_val = get_item("Itinerary", idx)
                airline_val = get_item("Airlines", idx)
                
                # Run validation check
                details_list = [hotel_val, sightseeing_val, itinerary_val, airline_val]
                if has_insufficient_data(details_list):
                    continue # Skip this package, it has missing info

                # Create card only if validation passes
                card = {
                    "name": pkg_name,
                    "type": current_type,
                    "hotel": hotel_val,
                    "sightseeing": sightseeing_val,
                    "itinerary": itinerary_val,
                    "airline": airline_val
                }

                if current_type == package_type_selected:
                    selected_type_packages.append(card)
                else:
                    other_type_packages.append(card)

    return render_template(
        "index.html",
        destination_options=destination_options,
        start_city_options=start_city_options,
        package_type_options=package_type_options,
        estimated_price=estimated_price,
        selected_type_packages=selected_type_packages,
        other_type_packages=other_type_packages,
        selected_filter=user_inputs["Package Type"] if user_inputs["Package Type"] else None,
        user_inputs=user_inputs,
        today_date_str=today_date_str # Pass today's date to template
    )

@app.route("/get_recommendations", methods=["POST"])
def get_recommendations():
    """
    API Endpoint called by JavaScript to get K-Means recommendations
    """
    if kmeans_model is None or df_travel_data is None:
        print("K-Means model not ready. Returning error.")
        return jsonify({"error": "Model not ready"}), 500

    try:
        data = request.json
        est_price = data.get("estimated_price")
        dest_str = data.get("destination")    
        pkg_str = data.get("package_type") 

        # Encode inputs to match model features
        dest_id = destination_id_mapping.get(dest_str, 0)
        pkg_id = package_type_mapping.get(pkg_str, 0)

        # Predict Cluster
        user_vector = [[est_price, dest_id, pkg_id]]
        user_scaled = scaler.transform(user_vector)
        cluster = kmeans_model.predict(user_scaled)[0]

        # Get all data in this cluster
        cluster_df = df_travel_data[df_travel_data['cluster'] == cluster]

        # FILTER 1: ONLY match user's selected package type 
        filtered_cluster_df = cluster_df[cluster_df[CSV_COL_PKG_ID] == pkg_id]

        # Get unique destinations from this *filtered* cluster
        unique_combos = filtered_cluster_df[[CSV_COL_DEST_ID, CSV_COL_PKG_ID]].drop_duplicates()

        results = []
        
        # Convert IDs back to readable cards using JSON mapping
        for _, row in unique_combos.iterrows():
            d_id = row[CSV_COL_DEST_ID]
            
            dest_name = id_to_dest_name_map.get(d_id)
            pkg_type_name = id_to_pkg_type_map.get(pkg_id) 

            if not dest_name or not pkg_type_name:
                continue

            # FILTER 2: Don't recommend the exact destination they already selected
            if dest_name == dest_str:
                continue

            # Retrieve details from static JSON
            dest_info = destination_full_mapping.get(dest_name, {})
            all_pkg_names = dest_info.get("Packages", [])
            all_pkg_types = dest_info.get("Package_Types", [])

            # Find specific packages matching the cluster's recommended type
            for idx, pname in enumerate(all_pkg_names):
                if idx < len(all_pkg_types) and all_pkg_types[idx] == pkg_type_name:
                    
                    # Helper for safe extraction
                    def get_val(k, i): 
                        l = dest_info.get(k, []); return l[i] if i < len(l) else "N/A"

                    # Get all details first
                    hotel_val = get_val("Hotels", idx)
                    sightseeing_val = get_val("Sightseeing", idx)
                    itinerary_val = get_val("Itinerary", idx)
                    airline_val = get_val("Airlines", idx)
                    
                    # Run validation check
                    details_list = [hotel_val, sightseeing_val, itinerary_val, airline_val]
                    if has_insufficient_data(details_list):
                        continue # Skip this package, it has missing info

                    results.append({
                        "name": pname,
                        "type": pkg_type_name,
                        "hotel": hotel_val,
                        "sightseeing": sightseeing_val,
                        "itinerary": itinerary_val,
                        "airline": airline_val,
                        "destination": dest_name # Add destination for clarity in the UI
                    })
                    
                    # Limit to 1 recommendation per destination to avoid clutter
                    break 

        # Return top 6 recommendations
        return jsonify(results[:6])

    except Exception as e:
        print(f"Error in recommendation: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    setup_kmeans() # Initialize K-Means
    app.run(debug=True)

