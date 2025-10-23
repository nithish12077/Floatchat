import os
import io
import re
import asyncio
import numpy as np
import pandas as pd
import xarray as xr
import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# --- Helper function for robustly opening NetCDF files ---
def open_argo_file(file_path):
    """Tries to open an ARGO NetCDF file using different engines."""
    ds = None
    try:
        ds = xr.open_dataset(file_path, engine="h5netcdf")
    except (OSError, IOError) as e:
        if 'signature' in str(e).lower():
            print(f"Info: h5netcdf failed for {os.path.basename(file_path)}. Trying netcdf4 engine.")
            try:
                ds = xr.open_dataset(file_path, engine="netcdf4")
            except Exception as e2:
                print(f"Warning: Could not open file {os.path.basename(file_path)} with netcdf4. Error: {e2}")
                return None
        else:
            print(f"Warning: Could not open file {os.path.basename(file_path)}. Error: {e}")
            return None
    except Exception as e:
        print(f"Warning: Unexpected error with {os.path.basename(file_path)}. Error: {e}")
        return None
    return ds


async def load_argo_index():
    """Scans local 'data' directory for .nc files and builds an in-memory index."""
    print("Scanning for local ARGO .nc files...")
    data_dir = "data"
    metadata_list = []

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"The '{data_dir}' directory was not found. Please add your .nc files.")

    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.nc'):
                file_path = os.path.join(root, file)
                ds = open_argo_file(file_path)

                if ds:
                    with ds:
                        lat = ds.LATITUDE.values[0]
                        lon = ds.LONGITUDE.values[0]
                        juld_val = ds.JULD.values[0]
                        if np.issubdtype(ds.JULD.dtype, np.datetime64):
                            date = pd.to_datetime(juld_val)
                        else:
                            date = pd.to_datetime(juld_val, origin='1950-01-01', unit='D')

                        wmo_id = str(ds.PLATFORM_NUMBER.values.astype(str)[0].strip())

                        metadata_list.append({
                            "file": file,
                            "date": date,
                            "latitude": lat,
                            "longitude": lon,
                            "ocean": ds.attrs.get('ocean', 'UNKNOWN'),
                            "wmo_id": wmo_id,
                            "date_update": date,
                        })

    if not metadata_list:
        raise ValueError("No valid ARGO .nc files found in 'data' directory.")

    df = pd.DataFrame.from_records(metadata_list)
    print(f"✅ Local data index created successfully with {len(df)} entries.")
    return df


# --- Pydantic model for structured LLM output ---
class ArgoQueryResponse(BaseModel):
    """Defines the structured JSON output for the AI model."""
    text_response: str = Field(description="User-friendly text summary of the findings.")
    wmo_ids: list[str] = Field(description="List of relevant ARGO float WMO IDs.")
    variables: list[str] = Field(description="Variables to plot (e.g., 'TEMP', 'PSAL').")
    visualization_type: str = Field(description="Type of visualization: 'plot_profile', 'plot_map', 'bar', 'pie', 'text_only'.")


def clean_profile_data(pressure_raw, values_raw):
    """Removes non-compliant JSON values (NaN, infinity) from profile data."""
    pressure = np.array(pressure_raw, dtype=float).flatten()
    values = np.array(values_raw, dtype=float).flatten()
    valid_mask = np.isfinite(values) & np.isfinite(pressure)
    return pressure[valid_mask].tolist(), values[valid_mask].tolist()


def clean_json_output(text: str) -> str:
    """Removes markdown code fences (```json ... ```) from model output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned


# --- AI Query Processing with Perplexity API ---
async def process_query_realtime(query: str, argo_df: pd.DataFrame):
    """Processes a user query using Perplexity API and returns structured visualization data."""
    load_dotenv()
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        raise EnvironmentError("PERPLEXITY_API_KEY not found in environment.")

    # Build natural language prompt
    data_context = argo_df.head(10).to_string(index=False)
    prompt_text = f"""
You are an expert oceanographic data assistant. Analyze the user’s query and provided ARGO data.
Respond ONLY with valid JSON matching this schema:
{ArgoQueryResponse.schema_json()}

User Query: "{query}"

Available Data Sample:
{data_context}
"""

    endpoint = "https://api.perplexity.ai/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "sonar",  # ✅ Valid model
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0
    }

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(endpoint, headers=headers, json=payload, timeout=30.0)
            resp.raise_for_status()
        except Exception as e:
            print(f"❌ Error invoking Perplexity API: {e}")
            return {
                "text_response": "Sorry, the AI query failed. Please try again later.",
                "map_data": {}, "profile_data": {}, "visualization_type": "text_only"
            }

        result = resp.json()

    # --- Parse the model’s output safely ---
    try:
        raw_output = result["choices"][0]["message"]["content"]
        cleaned_json = clean_json_output(raw_output)
        response_json = ArgoQueryResponse.parse_raw(cleaned_json).dict()
    except Exception as e:
        print(f"⚠️ Could not parse JSON output: {e}\nRaw output:\n{result}")
        return {
            "text_response": "The AI returned an unstructured response. Please rephrase your question.",
            "map_data": {}, "profile_data": {}, "visualization_type": "text_only"
        }

    # --- Extract info from response ---
    wmo_ids_to_fetch = response_json.get('wmo_ids', [])
    variables_to_plot = response_json.get('variables', [])
    viz_type = response_json.get('visualization_type', 'text_only')

    map_data = {'lat': [], 'lon': [], 'wmo_ids': []}
    profile_data, additional_text = {}, ""
    data_dir = "data"

    for wmo_id in wmo_ids_to_fetch:
        try:
            match = argo_df[argo_df['wmo_id'] == str(wmo_id)]
            if match.empty:
                continue
            latest = match.sort_values('date_update', ascending=False).iloc[0]
            file_path = os.path.join(data_dir, latest['file'])

            if viz_type == 'plot_map':
                map_data['lat'].append(latest['latitude'])
                map_data['lon'].append(latest['longitude'])
                map_data['wmo_ids'].append(str(wmo_id))

            if variables_to_plot:
                ds = open_argo_file(file_path)
                if ds:
                    with ds:
                        if 'TEMP' in variables_to_plot and 'TEMP' in ds:
                            pres, temp = clean_profile_data(ds['PRES'].values, ds['TEMP'].values)
                            if viz_type == 'text_only':
                                additional_text += f"\n- Avg temperature for {wmo_id}: {np.mean(temp):.2f}°C"
                            else:
                                profile_data.setdefault(str(wmo_id), {})['temp'] = {'pressure': pres, 'values': temp}
                        if 'PSAL' in variables_to_plot and 'PSAL' in ds:
                            pres, sal = clean_profile_data(ds['PRES'].values, ds['PSAL'].values)
                            if viz_type == 'text_only':
                                additional_text += f"\n- Avg salinity for {wmo_id}: {np.mean(sal):.2f} PSU"
                            else:
                                profile_data.setdefault(str(wmo_id), {})['sal'] = {'pressure': pres, 'values': sal}
        except Exception as e:
            print(f"⚠️ Error processing {wmo_id}: {e}")

    final_text = response_json.get("text_response", "") + additional_text
    fleet_status = {
        "total_floats": argo_df['wmo_id'].nunique(),
        "files_loaded": len([f for f in os.listdir(data_dir) if f.endswith('.nc')])
    }

    return {
        "text_response": final_text.strip(),
        "map_data": map_data,
        "profile_data": profile_data,
        "visualization_type": viz_type,
        "fleet_status": fleet_status
    }
