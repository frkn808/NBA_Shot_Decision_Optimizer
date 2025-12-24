"""
A Streamlit Dashboard for NBA Teams to Analyze Their Game Logs,
Incorporating Home/Away Logic and Enhanced UI Elements.
""" 

import streamlit as st
import streamlit_authenticator as stauth
import bcrypt
import base64
import pandas as pd
import random
from datetime import datetime
from nba_api.stats.endpoints import leaguegamelog

# ==========================================
# 1. Design & Layout Funktionen (UNVERÄNDERT)
# ==========================================

# --- A. Bild zu Base64 ---
@st.cache_data
def get_base64_of_bin_file(bin_file):
    try:
        with open(bin_file, 'rb') as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except FileNotFoundError:
        return None

# --- B. Das NBA Design setzen ---
def set_nba_style():
    style = """
    <style>
    .stApp {
        background: rgb(29,66,138);
        background: linear-gradient(135deg, rgba(29,66,138,1) 0%, rgba(10,10,10,1) 50%, rgba(200,16,46,1) 100%);
        background-attachment: fixed;
        color: white;
    }
    div[data-testid="stForm"] {
        background-color: rgba(0, 0, 0, 0.6);
        border: 1px solid #1D428A;
        border-radius: 15px;
        padding: 20px;
    }
    .stTextInput > label { color: #ffffff !important; }
    .stButton > button {
        width: 100%; border-radius: 8px; font-weight: bold;
    }
    </style>
    """
    st.markdown(style, unsafe_allow_html=True)

# --- C. Der Header ---
def create_transparent_header(left_logo_path, right_logo_path, title_text):
    left_b64 = get_base64_of_bin_file(left_logo_path)
    right_b64 = get_base64_of_bin_file(right_logo_path)

    left_img = f'<img src="data:image/png;base64,{left_b64}" class="img-left">' if left_b64 else '<div class="logo-text">HM</div>'
    right_img = f'<img src="data:image/png;base64,{right_b64}" class="img-right">' if right_b64 else '<div class="logo-text">NBA</div>'

    header_html = f"""
    <style>
        .header-container {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 20px; margin-bottom: 40px; }}
        .img-left {{ height: 80px; width: auto; }}
        .img-right {{ height: 160px; width: auto; }}
        .header-title {{ flex-grow: 1; text-align: center; padding: 0 20px; }}
        .header-title h1 {{
            margin: 0; font-family: 'Helvetica Neue', Arial, sans-serif;
            font-weight: 900; font-size: 3rem; color: #FFFFFF;
            text-transform: uppercase; letter-spacing: 3px;
            text-shadow: 4px 4px 0px #1D428A; line-height: 1.1;
        }}
        @media (max-width: 600px) {{
            .header-title h1 {{ font-size: 1.4rem; }}
            .img-left {{ height: 50px; .img-right {{ height: 70px; }}
        }}
    </style>
    <div class="header-container">
        <div class="logo-box">{left_img}</div>
        <div class="header-title"><h1>{title_text}</h1></div>
        <div class="logo-box">{right_img}</div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)

# ==========================================
# 2. Daten & Logik (NEU & ANGEPASST)
# ==========================================
NBA_TEAMS = [
    "Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets",
    "Chicago Bulls", "Cleveland Cavaliers", "Dallas Mavericks", "Denver Nuggets",
    "Detroit Pistons", "Golden State Warriors", "Houston Rockets", "Indiana Pacers",
    "Los Angeles Clippers", "Los Angeles Lakers", "Memphis Grizzlies", "Miami Heat",
    "Milwaukee Bucks", "Minnesota Timberwolves", "New Orleans Pelicans", "New York Knicks",
    "Oklahoma City Thunder", "Orlando Magic", "Philadelphia 76ers", "Phoenix Suns",
    "Portland Trail Blazers", "Sacramento Kings", "San Antonio Spurs", "Toronto Raptors",
    "Utah Jazz", "Washington Wizards"
]

@st.cache_data
def get_credentials():
    users_dict = {}
    for team in NBA_TEAMS:
        username = team.replace(" ", "_").lower()
        password_plain = f"{username}_123"
        hashed_pw = bcrypt.hashpw(password_plain.encode(), bcrypt.gensalt()).decode()
        users_dict[username] = {"name": team, "password": hashed_pw, "email": f"{username}@nba.com"}
    return {"usernames": users_dict}

# --- NEU: Mock Gamelog Ersteller (Simuliert deine echte Datenstruktur) ---
@st.cache_data
def load_gamelog_data():
    """
    Erstellt ein DataFrame im Format, das du beschrieben hast:
    2 Zeilen pro Spiel (Home/Away).
    """
    game_log = leaguegamelog.LeagueGameLog(
    season='2024-25', 
    season_type_all_star='Regular Season' 
    ).get_data_frames()[0]

    game_log['IS_HOME'] = game_log.apply(
    lambda row: 1 if ' vs.' in row['MATCHUP'] else 0, axis=1)

    return game_log

# --- NEU: Logik zum Zusammenführen der Zeilen ---
def process_gamelog_for_dashboard(df_gamelog, my_team_name):
    """
    Nimmt das raw gamelog (2 Zeilen pro Spiel) und baut eine Liste 
    für das Dashboard des eingeloggten Teams.
    """
    # 1. Filter: Nur Zeilen, wo "TEAM_NAME" == mein Team ist
    my_games = df_gamelog[df_gamelog["TEAM_NAME"] == my_team_name].copy()
    
    dashboard_data = []
    
    for _, my_row in my_games.iterrows():
        game_id = my_row["GAME_ID"]
        is_home = my_row["IS_HOME"] # Boolean aus deiner Spalte
        
        # 2. Den Gegner finden (Die andere Zeile mit derselben GAME_ID)
        opponent_row = df_gamelog[
            (df_gamelog["GAME_ID"] == game_id) & 
            (df_gamelog["TEAM_NAME"] != my_team_name)
        ]
        
        if not opponent_row.empty:
            opp_row = opponent_row.iloc[0]
            opp_team = opp_row["TEAM_NAME"]
            opp_pts = opp_row["PTS"]
            
            # Daten für die Anzeige strukturieren
            dashboard_data.append({
                "GameID": game_id,
                "Datum": my_row["GAME_DATE"], # Format ggf. anpassen
                "Home Team": my_team_name if is_home else opp_team,
                "Away Team": opp_team if is_home else my_team_name,
                "Home Score": my_row["PTS"] if is_home else opp_pts,
                "Away Score": opp_pts if is_home else my_row["PTS"],
                # Zusatzinfos für Detailansicht später
                "My PTS": my_row["PTS"],
                "Opp PTS": opp_pts,
                "WL": my_row["WL"]
            })
            
    # Sortieren nach Datum (neueste zuerst)
    df_final = pd.DataFrame(dashboard_data)
    if not df_final.empty:
        df_final = df_final.sort_values(by="Datum", ascending=False)
        
    return df_final

# --- Logo Fetcher (ESPN CDN) ---
def get_team_logo_url(team_name):
    slug_map = {
        "Hawks": "ATL", "Celtics": "BOS", "Nets": "BKN", "Hornets": "CHA", "Bulls": "CHI",
        "Cavaliers": "CLE", "Mavericks": "DAL", "Nuggets": "DEN", "Pistons": "DET",
        "Warriors": "GSW", "Rockets": "HOU", "Pacers": "IND", "Clippers": "LAC",
        "Lakers": "LAL", "Grizzlies": "MEM", "Heat": "MIA", "Bucks": "MIL",
        "Timberwolves": "MIN", "Pelicans": "NOP", "Knicks": "NYK", "Thunder": "OKC",
        "Magic": "ORL", "76ers": "PHI", "Suns": "PHX", "Trail Blazers": "POR",
        "Kings": "SAC", "Spurs": "SAS", "Raptors": "TOR", "Jazz": "UTA", "Wizards": "WAS"
    }
    # Falls Teamname nicht gefunden wird, nimm NBA Logo
    try:
        key = team_name.split(" ")[-1]
        code = slug_map.get(key, "NBA")
        return f"https://a.espncdn.com/i/teamlogos/nba/500/{code.lower()}.png"
    except:
        return "https://a.espncdn.com/i/teamlogos/nba/500/nba.png"

# ==========================================
# 3. Hauptprogramm
# ==========================================

set_nba_style()
create_transparent_header("hm_logo.png", "nba_logo.png", "SHOT DECISION OPTIMIZER")

credentials = get_credentials()
authenticator = stauth.Authenticate(credentials, "nba_cookie_final", "nba_key_final", cookie_expiry_days=1)

if 'selected_game' not in st.session_state:
    st.session_state.selected_game = None

# --- A. Login Screen ---
if not st.session_state.get("authentication_status"):
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.write("\n\n")
        authenticator.login(location="main")

# --- B. Eingeloggt ---
if st.session_state["authentication_status"]:
    user_data = credentials["usernames"][st.session_state["username"]]
    my_team_name = user_data['name'] # Z.B. "Atlanta Hawks"

    # Header-Bereich
    c1, c2, c3 = st.columns([2, 4, 2])
    with c2:
        st.markdown(f"<h3 style='text-align: center; margin:0;'>Dashboard: {my_team_name}</h3>", unsafe_allow_html=True)
    with c3:
        authenticator.logout("Logout", location="main")
    st.divider()

    # --- DATEN LADEN & VERARBEITEN ---
    # 1. Das rohe Gamelog laden (hier simuliert, bei dir evtl aus CSV/DB)
    raw_gamelog = load_gamelog_data()
    
    # 2. Die Daten für das Dashboard aufbereiten (Home vs Away Logik)
    df_dashboard = process_gamelog_for_dashboard(raw_gamelog, my_team_name)

    # --- VIEW LOGIK ---
    
    # 1. DETAILANSICHT
    if st.session_state.selected_game is not None:
        game = st.session_state.selected_game
        
        if st.button("← Zurück zur Übersicht"):
            st.session_state.selected_game = None
            st.rerun()
            
        st.markdown(f"## {game['Home Team']} vs {game['Away Team']}")
        st.write(f"Game ID: {game['GameID']}")
        
        # Beispielinhalt
        c1, c2 = st.columns(2)
        c1.metric(label=game['Home Team'], value=game['Home Score'])
        c2.metric(label=game['Away Team'], value=game['Away Score'])
        
        st.info("Hier kommen später Shot-Charts und Video-Clips hin.")

    # 2. LISTENANSICHT
    else:
        if df_dashboard.empty:
            st.warning(f"Keine Spiele für {my_team_name} im Gamelog gefunden.")
        else:
            st.write(f"Saison Übersicht - {len(df_dashboard)} Spiele")
            
            for index, row in df_dashboard.iterrows():
                # Daten aus der aufbereiteten Zeile
                is_home_game = (row["Home Team"] == my_team_name)
                
                # Sieg oder Niederlage bestimmen
                win = row["WL"] == "W"
                color = "#4CAF50" if win else "#C8102E" # Grün / Rot
                result_char = "W" if win else "L"

                with st.container():
                    # Farbiger Rand links
                    st.markdown(f"""
                    <div style="
                        background-color: rgba(0,0,0,0.4); 
                        border-left: 6px solid {color}; 
                        border-radius: 8px; 
                        padding: 15px; 
                        margin-bottom: 15px;">
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Layout Grid
                    col_date, col_logos, col_res, col_btn = st.columns([1.5, 3, 1.5, 2])
                    
                    with col_date:
                        st.write(f"**{row['Datum']}**")
                        st.caption("Heim" if is_home_game else "Auswärts")
                    
                    with col_logos:
                        sc1, sc2, sc3 = st.columns([1, 0.5, 1])
                        with sc1: st.image(get_team_logo_url(row["Home Team"]), width=40)
                        with sc2: st.write("vs")
                        with sc3: st.image(get_team_logo_url(row["Away Team"]), width=40)

                    with col_res:
                        st.markdown(f"<h3 style='margin:0'>{row['Home Score']}:{row['Away Score']}</h3>", unsafe_allow_html=True)
                        st.caption(f"Result: {result_char}")

                    with col_btn:
                        if st.button("Analyse öffnen >", key=f"btn_{row['GameID']}"):
                            st.session_state.selected_game = row.to_dict()
                            st.rerun()
                
                st.write("") 

elif st.session_state["authentication_status"] is False:
    st.error("Login fehlgeschlagen.")