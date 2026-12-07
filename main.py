#====================================== Phase I
from pathlib import Path

import pandas as pd
import dash as dash
from dash import dcc, html
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output, State, ClientsideFunction
import plotly.express as px
import plotly.graph_objects as go
import backend

# seaborn look for every plotly figure, like the Sep 24 class code
px.defaults.template = 'seaborn'

#================================
# Load lap data from backend.py (real OpenF1 data via pipeline/)
#================================
f1_df = backend.load_laps()
season_list = sorted(f1_df['season'].unique().tolist())
# features from the proposal
# numerical: lap time, speed trap speed, tire life, track temp, air temp, sector times
# categorical: driver, tire compound, event, session, team
num_features = ['lap_time', 'speed', 'tire_life', 'track_temp', 'air_temp',
                'sector1', 'sector2', 'sector3']
cat_features = ['driver', 'tires', 'race', 'session', 'team']

ALL_SESSIONS = 'All sessions'

# first lap start of every session, used to list races and sessions in calendar order
session_dates = f1_df.groupby(['season', 'race', 'session'])['date'].min().reset_index()


def races_in(season_pick):
    season_dates = session_dates[session_dates['season'] == season_pick]
    return season_dates.groupby('race')['date'].min().sort_values().index.tolist()


def sessions_in(season_pick, race_pick):
    event_dates = session_dates[(session_dates['season'] == season_pick) &
                                (session_dates['race'] == race_pick)]
    return event_dates.sort_values('date')['session'].tolist()


def default_race(season_pick, race_options):
    # first Grand Prix of the season (skip pre-season testing, which has no race)
    for race_name in race_options:
        if 'Race' in sessions_in(season_pick, race_name):
            return race_name
    return race_options[0]


def default_session(session_options):
    return 'Race' if 'Race' in session_options else ALL_SESSIONS


def slice_laps(season_pick, race_pick, session_pick, driver_pick, clean_only=False):
    """Laps for the filter bar. clean_only keeps representative laps (no pit,
    safety car or outlier laps), which is what the pace charts should use."""
    row_mask = (f1_df['season'] == season_pick) & (f1_df['race'] == race_pick)
    if session_pick and session_pick != ALL_SESSIONS:
        row_mask &= f1_df['session'] == session_pick
    if clean_only:
        row_mask &= f1_df['is_clean']
    df_slice = f1_df[row_mask]
    if driver_pick:
        df_slice = df_slice[df_slice['driver'].isin(driver_pick)]
    return df_slice


def drivers_in(season_pick, race_pick, session_pick):
    return sorted(slice_laps(season_pick, race_pick, session_pick, None)['driver'].dropna().unique())


def empty_fig(message):
    fig = go.Figure()
    fig.update_layout(xaxis_visible=False, yaxis_visible=False,
                      annotations=[dict(text=message, showarrow=False, font=dict(size=16))])
    return fig


# starting values for the filter bar
start_season = season_list[-1]
start_races = races_in(start_season)
start_race = default_race(start_season, start_races)
start_sessions = sessions_in(start_season, start_race)
start_session = default_session(start_sessions)
start_drivers = drivers_in(start_season, start_race, start_session)


#====================================== Phase II
my_app = dash.Dash('F1 Dashboard',
                   # assets/replay.js runs the race replay in the browser
                   assets_folder=str(Path(__file__).resolve().parent / 'assets'),
                   external_stylesheets=[dbc.themes.BOOTSTRAP],
                   suppress_callback_exceptions=True,
                   # gzip responses; a race replay is ~3 MB of JSON, ~1 MB compressed
                   compress=True)

# gunicorn uses this to run the app inside Docker on Google Cloud
server = my_app.server

#====================================== Phase III
my_app.layout = dbc.Container([
    html.H2('F1 Lap Analytics Dashboard', className='text-center mt-4 mb-4'),

    #================================
    # Filter bar, updates every tab
    #================================
    dbc.Card([
        dbc.CardHeader('Filters'),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Label('Season'),
                    dcc.Dropdown(id='pick_season', options=season_list, value=start_season, clearable=False),
                ], width=2),
                dbc.Col([
                    dbc.Label('Race'),
                    dcc.Dropdown(id='pick_race', options=start_races, value=start_race, clearable=False),
                ], width=3),
                dbc.Col([
                    dbc.Label('Session'),
                    dcc.Dropdown(id='pick_session', options=[ALL_SESSIONS] + start_sessions,
                                 value=start_session, clearable=False),
                ], width=2),
                dbc.Col([
                    dbc.Label('Drivers'),
                    dcc.Dropdown(id='pick_drivers', options=start_drivers, value=start_drivers, multi=True),
                ], width=5),
            ]),
        ]),
    ], className='mb-4'),

    dcc.Tabs(id='f1_tabs', value='overview',
             children=[
                 dcc.Tab(label='Overview', value='overview'),
                 dcc.Tab(label='Lap Times', value='laps'),
                 dcc.Tab(label='Consistency', value='consistency'),
                 dcc.Tab(label='Tires', value='tires'),
                 dcc.Tab(label='Numerical Explorer', value='explorer'),
                 dcc.Tab(label='Analytics', value='analytics'),
                 dcc.Tab(label='Race Replay', value='replay'),
             ]),
    html.Div(id='layout', className='mt-3'),

], fluid=True)

#================================
# Define the layout for each tab
#================================
overview_layout = html.Div([
    html.Div(id='summary'),
    html.Br(),
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader('Descriptive statistics of lap time'),
                dbc.CardBody([
                    dbc.Label('Group by'),
                    dbc.RadioItems(id='stat_group',
                                   options=[{'label': 'Driver', 'value': 'driver'},
                                            {'label': 'Team', 'value': 'team'},
                                            {'label': 'Tire', 'value': 'tires'},
                                            {'label': 'Session', 'value': 'session'}],
                                   value='driver', inline=True),
                    html.Br(),
                    html.Div(id='stats_table'),
                ]),
            ]),
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader('Correlation matrix'),
                dbc.CardBody([dcc.Graph(id='corr_graph')]),
            ]),
        ], width=6),
    ]),
])

laps_layout = html.Div([
    dcc.Graph(id='lap_graph'),
])

consistency_layout = html.Div([
    dbc.Label('Group lap time by'),
    dbc.RadioItems(id='box_group',
                   options=[{'label': 'Driver', 'value': 'driver'},
                            {'label': 'Tire compound', 'value': 'tires'},
                            {'label': 'Team', 'value': 'team'}],
                   value='driver', inline=True),
    dcc.Graph(id='box_graph'),
])

tires_layout = html.Div([
    dbc.RadioItems(id='tire_view',
                   options=[{'label': 'Bar', 'value': 'Bar'},
                            {'label': 'Pie', 'value': 'Pie'}],
                   value='Bar', inline=True),
    dcc.Graph(id='tire_graph'),
])

explorer_layout = html.Div([
    dbc.Row([
        dbc.Col([
            dbc.Label('Feature'),
            dcc.Dropdown(id='pick_feature', options=num_features, value='lap_time', clearable=False),
        ], width=4),
        dbc.Col([
            dbc.Label('Plot type'),
            dbc.RadioItems(id='chart_type',
                           options=[{'label': 'Histogram', 'value': 'Histogram'},
                                    {'label': 'Scatter', 'value': 'Scatter'},
                                    {'label': 'Box', 'value': 'Box'}],
                           value='Histogram', inline=True),
        ], width=4),
        dbc.Col([
            dbc.Label('Scatter x axis'),
            dcc.Dropdown(id='pick_x', options=num_features, value='tire_life', clearable=False),
        ], width=4),
    ]),
    html.Br(),
    dbc.Label('Number of bins (histogram)'),
    dcc.Slider(id='bins', min=10, max=60, step=10, value=30),
    dcc.Graph(id='explore_graph'),
])

#================================
# Race replay: the whole race is sent to the browser once (replay_data) and
# assets/replay.js moves the cars, so playback stays smooth at any speed
#================================
replay_layout = html.Div([
    html.Div(id='replay_message'),
    html.Div(id='replay_body', children=[
        dbc.Row([
            dbc.Col(html.Button('▶ Play', id='replay_play', n_clicks=0,
                                className='btn btn-primary'), width='auto'),
            dbc.Col([
                dbc.Label('Speed', className='me-2 mb-0'),
                dcc.Dropdown(id='replay_speed', clearable=False, value=10, style={'width': '110px'},
                             options=[{'label': f'{x}x', 'value': x} for x in [1, 2, 5, 10, 20, 50]]),
            ], width='auto', className='d-flex align-items-center'),
            dbc.Col(html.Small('Drag the slider to jump to any lap. Drivers not picked in the '
                               'filter bar are dimmed.', className='text-muted'),
                    className='d-flex align-items-center'),
        ], className='mb-2 g-3'),
        dcc.Slider(id='replay_time', min=0, max=1, value=0, step=0.5, updatemode='drag'),
        dcc.Graph(id='replay_graph', style={'height': '720px'},
                  config={'displayModeBar': False}),
    ]),
    dcc.Store(id='replay_data'),
    dcc.Interval(id='replay_tick', interval=100, disabled=True),
])

analytics_layout = html.Div([
    dbc.RadioItems(id='analytics_view',
                   options=[{'label': 'PCA', 'value': 'PCA'},
                            {'label': 'LDA', 'value': 'LDA'},
                            {'label': 'K Means', 'value': 'K Means'},
                            {'label': 'Classification', 'value': 'Classification'}],
                   value='PCA', inline=True),
    html.Div(id='analytics_output'),
])

#================================
# Global callback, picks the tab layout
#================================
@my_app.callback(Output('layout', 'children'),
                 [Input('f1_tabs', 'value')])

def update_layout(value):
    if value == 'overview':
        return overview_layout
    elif value == 'laps':
        return laps_layout
    elif value == 'consistency':
        return consistency_layout
    elif value == 'tires':
        return tires_layout
    elif value == 'explorer':
        return explorer_layout
    elif value == 'analytics':
        return analytics_layout
    elif value == 'replay':
        return replay_layout


#================================
# Linked filters: season -> race -> session -> drivers
# Keep the current pick when it is still valid, otherwise fall back to a default
#================================
@my_app.callback([Output('pick_race', 'options'), Output('pick_race', 'value')],
                 [Input('pick_season', 'value')],
                 [State('pick_race', 'value')])

def update_races(season_pick, race_now):
    race_options = races_in(season_pick)
    race_value = race_now if race_now in race_options else default_race(season_pick, race_options)
    return race_options, race_value


@my_app.callback([Output('pick_session', 'options'), Output('pick_session', 'value')],
                 [Input('pick_season', 'value'), Input('pick_race', 'value')],
                 [State('pick_session', 'value')])

def update_sessions(season_pick, race_pick, session_now):
    session_options = sessions_in(season_pick, race_pick)
    if session_now in session_options or session_now == ALL_SESSIONS:
        session_value = session_now
    else:
        session_value = default_session(session_options)
    return [ALL_SESSIONS] + session_options, session_value


@my_app.callback([Output('pick_drivers', 'options'), Output('pick_drivers', 'value')],
                 [Input('pick_season', 'value'), Input('pick_race', 'value'), Input('pick_session', 'value')],
                 [State('pick_drivers', 'value')])

def update_drivers(season_pick, race_pick, session_pick, drivers_now):
    driver_options = drivers_in(season_pick, race_pick, session_pick)
    kept_drivers = [code for code in (drivers_now or []) if code in driver_options]
    return driver_options, kept_drivers or driver_options


filter_inputs = [Input('pick_season', 'value'),
           Input('pick_race', 'value'),
           Input('pick_session', 'value'),
           Input('pick_drivers', 'value')]

#====================================== Phase IV
#================================
# callback for Overview
#================================
@my_app.callback(Output('summary', 'children'), filter_inputs)

def show_summary(season_pick, race_pick, session_pick, driver_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick)
    card_vals = [('Total laps', f'{len(f1_df):,}'),
               ('Races', f1_df['race'].nunique()),
               ('Drivers', f1_df['driver'].nunique()),
               ('Seasons', f1_df['season'].nunique()),
               ('Laps in filter', f'{len(df_slice):,}'),
               ('Clean laps in filter', f"{int(df_slice['is_clean'].sum()):,}")]
    card_list = [dbc.Col(dbc.Card(dbc.CardBody([html.H6(label_txt), html.H3(f'{label_num}')]),
                              className='text-center')) for label_txt, label_num in card_vals]
    return dbc.Row(card_list)


@my_app.callback(Output('stats_table', 'children'),
                 filter_inputs + [Input('stat_group', 'value')])

def show_stats(season_pick, race_pick, session_pick, driver_pick, group_col):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, clean_only=True)
    if df_slice.empty:
        return html.P('No clean laps for this filter.')
    stat_df = df_slice.groupby(group_col)['lap_time'].agg(['count', 'mean', 'median', 'std']).round(3)
    stat_df.reset_index(inplace=True)
    return dbc.Table.from_dataframe(stat_df, striped=True, bordered=True, hover=True)


@my_app.callback(Output('corr_graph', 'figure'), filter_inputs)

def show_corr(season_pick, race_pick, session_pick, driver_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, clean_only=True)
    # drop columns that never change or are mostly empty, correlation is undefined for them
    keep_cols = [c for c in num_features if df_slice[c].count() > 2 and df_slice[c].std() > 0]
    if len(keep_cols) < 2:
        return empty_fig('Not enough clean laps for a correlation matrix')
    corr_df = df_slice[keep_cols].corr().round(2)
    return px.imshow(corr_df, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)

#================================
# callback for Lap Times
#================================
@my_app.callback(Output('lap_graph', 'figure'), filter_inputs)

def show_laps(season_pick, race_pick, session_pick, driver_pick):
    # lap-by-lap lines only make sense inside one session; default to the race
    one_session = session_pick if session_pick != ALL_SESSIONS else 'Race'
    race_laps = slice_laps(season_pick, race_pick, one_session, driver_pick, clean_only=True)
    if race_laps.empty:
        return empty_fig(f'No clean {one_session} laps for this filter')
    race_laps = race_laps.sort_values(['driver', 'lap'])
    fig_laps = px.line(race_laps, x='lap', y='lap_time', color='driver',
                       hover_data=['tires', 'tire_life'],
                       title=f'Lap times: {race_pick} {season_pick}, {one_session} (clean laps)')
    # custom tooltip, Lecture 6 Plotly
    fig_laps.update_traces(hovertemplate='Lap %{x}<br>Time %{y:.3f} s<extra></extra>')
    fig_laps.update_layout(xaxis_title='Lap', yaxis_title='Lap time (s)')
    return fig_laps

#================================
# callback for Consistency
#================================
@my_app.callback(Output('box_graph', 'figure'),
                 filter_inputs + [Input('box_group', 'value')])

def show_box(season_pick, race_pick, session_pick, driver_pick, box_col):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, clean_only=True)
    if df_slice.empty:
        return empty_fig('No clean laps for this filter')
    return px.box(df_slice, x=box_col, y='lap_time', color=box_col,
                  title=f'Lap time by {box_col} (clean laps)')

#================================
# callback for Tires
#================================
@my_app.callback(Output('tire_graph', 'figure'),
                 filter_inputs + [Input('tire_view', 'value')])

def show_tires(season_pick, race_pick, session_pick, driver_pick, value):
    # every lap counts here (pit and safety car laps still use tires)
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick)
    if df_slice['tires'].count() == 0:
        return empty_fig('No tire data for this filter')
    if value == 'Bar':
        # laps for each tire compound per team
        team_tire_df = df_slice.groupby(['team', 'tires']).size().reset_index(name='laps')
        fig_bar = px.bar(team_tire_df, x='team', y='laps', color='tires', barmode='group',
                         title='Laps on each tire compound per team')
        fig_bar.update_layout(xaxis={'categoryorder': 'total descending'})
        return fig_bar

    # share of laps on each tire compound
    tire_df = df_slice['tires'].value_counts().reset_index()
    tire_df.columns = ['tire', 'laps']
    return px.pie(tire_df, names='tire', values='laps', title='Share of laps on each tire compound')

#================================
# callback for Numerical Explorer
#================================
@my_app.callback(Output('explore_graph', 'figure'),
                 filter_inputs + [Input('pick_feature', 'value'),
                            Input('chart_type', 'value'),
                            Input('pick_x', 'value'),
                            Input('bins', 'value')])

def show_explorer(season_pick, race_pick, session_pick, driver_pick, y_feat, plot_type, x_feat, bins):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, clean_only=True)
    if df_slice.empty:
        return empty_fig('No clean laps for this filter')

    if plot_type == 'Histogram':
        return px.histogram(df_slice, x=y_feat, nbins=bins, title=f'Distribution of {y_feat}')
    if plot_type == 'Box':
        return px.box(df_slice, x='driver', y=y_feat, title=f'{y_feat} by driver')
    # color by track temp to show how it affects pace
    dot_color = 'track_temp' if 'track_temp' not in (x_feat, y_feat) else 'tires'
    return px.scatter(df_slice, x=x_feat, y=y_feat, color=dot_color,
                      hover_data=['driver', 'lap', 'tires'],
                      title=f'{y_feat} vs {x_feat}')

#================================
# callback for Analytics (clf_out from backend.py)
#================================
@my_app.callback(Output('analytics_output', 'children'),
                 [Input('analytics_view', 'value')])

def show_analytics(value):
    summary = backend.get_analytics_summary()
    data_note = (f"Fitted on {summary['data']['laps']:,} clean dry-tyre laps from "
                 f"{summary['data']['sessions']} Race and Sprint sessions "
                 f"({min(summary['data']['seasons'])}-{max(summary['data']['seasons'])}). "
                 f"Pace features are relative to the same session, so circuits are comparable.")
    compound_order = {'label': ['SOFT', 'MEDIUM', 'HARD'], 'tires': ['SOFT', 'MEDIUM', 'HARD']}
    compound_colors = {'SOFT': '#da291c', 'MEDIUM': '#ffd12e', 'HARD': '#9a9a9a'}

    if value == 'PCA':
        pca_df, var_ratio = backend.get_pca()
        fig_scatter = px.scatter(pca_df, x='PC1', y='PC2', color='label', opacity=0.5,
                                 category_orders=compound_order, color_discrete_map=compound_colors,
                                 title='PCA: first two components, colored by tire compound')
        var_df = pd.DataFrame({'component': [f'PC{i + 1}' for i in range(len(var_ratio))],
                            'cumulative explained variance': pd.Series(var_ratio).cumsum()})
        fig_line = px.line(var_df, x='component', y='cumulative explained variance', markers=True,
                       title='Cumulative explained variance')
        loadings = pd.DataFrame(summary['pca']['loadings'])
        return [html.P(data_note, className='text-muted'),
                dcc.Graph(figure=fig_scatter), dcc.Graph(figure=fig_line),
                html.H6('What the first two components are made of (loadings)'),
                dbc.Table.from_dataframe(loadings, striped=True, bordered=True, hover=True, size='sm')]

    if value == 'LDA':
        lda_df = backend.get_lda()
        lda_acc = summary['lda']['test_accuracy']
        return [html.P(data_note + f' Points are from held-out sessions; LDA classifies them with '
                       f'{lda_acc:.1%} accuracy.', className='text-muted'),
                dcc.Graph(figure=px.scatter(lda_df, x='LD1', y='LD2', color='tires', opacity=0.5,
                                            category_orders=compound_order,
                                            color_discrete_map=compound_colors,
                                            title='LDA: separation between tire compounds'))]

    if value == 'K Means':
        cluster_df = backend.get_clusters()
        if cluster_df is None:
            return dbc.Alert('Driving-style clusters need car telemetry. Build it with: '
                             'python -m pipeline.build --telemetry Race --telemetry-seasons 2025, '
                             'then python -m pipeline.analytics', color='secondary')
        info = summary['clusters']
        fig_km = px.scatter(cluster_df, x='throttle_pct', y='braking_pct', color='cluster',
                            hover_data=['driver', 'team', 'event_name', 'corner_speed'],
                            title='Driving style clusters (one point per driver per race)',
                            labels={'throttle_pct': 'Full-throttle time vs field (percentage points)',
                                    'braking_pct': 'Braking time vs field (percentage points)',
                                    'corner_speed': 'Corner speed vs field (km/h)'})
        fig_km.add_hline(y=0, line_dash='dot', line_color='gray')
        fig_km.add_vline(x=0, line_dash='dot', line_color='gray')
        return [html.P(f"K-means (k={info['k']}) on {info['n_points']} driver-race averages from "
                       f"{', '.join(str(s) for s in info['seasons'])} race telemetry: share of the lap at "
                       f"full throttle, share of the lap braking, and minimum corner speed, each "
                       f"compared with the field average at the same race. Telemetry can't separate car from "
                       f"driver, so styles also reflect car performance: faster cars carry more corner "
                       f"speed.", className='text-muted'),
                dcc.Graph(figure=fig_km)]

    clf_out = backend.get_classification()
    fig_cm = px.imshow(clf_out['confusion'], text_auto=True,
                     labels={'x': 'Predicted', 'y': 'Actual'}, title='Confusion matrix (held-out sessions)')
    fig_imp = px.bar(clf_out['importance'].sort_values('importance'), x='importance', y='feature',
                     orientation='h', title='Feature importance (drop in balanced accuracy when shuffled)')
    return [html.H4(f"Tire compound classifier accuracy: {clf_out['accuracy']:.1%}"),
            html.P(f"Random forest tested on {clf_out['n_test']:,} laps from {clf_out['n_test_sessions']} "
                   f"sessions it never saw. Balanced accuracy {clf_out['balanced_accuracy']:.1%} "
                   f"(chance is 33.3%); always guessing the most common compound scores "
                   f"{clf_out['baseline_accuracy']:.1%} accuracy. A model using only strategy "
                   f"(stint number, tyre age, race progress) reaches "
                   f"{clf_out['strategy_only_balanced_accuracy']:.1%} balanced accuracy, so lap timing "
                   f"adds little: compound pace differences are small next to fuel load and traffic.",
                   className='text-muted'),
            dcc.Graph(figure=fig_cm),
            dcc.Graph(figure=fig_imp)]


#================================
# callbacks for Race Replay
# Server: load the picked race. Browser (assets/replay.js): play/pause, advance the
# race clock on each tick, and draw cars, leaderboard, lap counter and flags.
#================================
@my_app.callback([Output('replay_data', 'data'),
                  Output('replay_message', 'children'),
                  Output('replay_body', 'style'),
                  Output('replay_time', 'min'),
                  Output('replay_time', 'max'),
                  Output('replay_time', 'marks'),
                  Output('replay_time', 'value')],
                 [Input('pick_season', 'value'),
                  Input('pick_race', 'value'),
                  Input('pick_session', 'value')])

def load_replay(season_pick, race_pick, session_pick):
    replay = backend.get_replay(season_pick, race_pick, session_pick)
    if replay is None:
        _, session_name = backend.replay_session_key(season_pick, race_pick, session_pick)
        if session_name not in backend.REPLAY_SESSIONS:
            why = (f'Replays are available for Race and Sprint sessions. '
                   f'Pick one in the Session filter (currently {session_name}).')
        else:
            why = (f'No replay has been built for the {season_pick} {race_pick} {session_name}. '
                   f'Build one with: python -m pipeline.replay --seasons {season_pick}')
        return None, dbc.Alert(why, color='secondary'), {'display': 'none'}, 0, 1, {}, 0

    # slider marks every 10 laps
    lap_marks = {lap_t: f'L{lap_no}' for lap_t, lap_no in replay['laps']
                 if lap_no == 1 or lap_no % 10 == 0}
    title = html.H5(f"{replay['season']} {replay['event_name']}: {replay['session_type']}")
    return (replay, title, {}, replay['t_start'], replay['t_end'], lap_marks, replay['t_start'])


my_app.clientside_callback(
    ClientsideFunction(namespace='replay', function_name='togglePlay'),
    [Output('replay_tick', 'disabled'), Output('replay_play', 'children')],
    [Input('replay_play', 'n_clicks'), Input('replay_data', 'data')],
    [State('replay_tick', 'disabled')])

my_app.clientside_callback(
    ClientsideFunction(namespace='replay', function_name='advance'),
    Output('replay_time', 'value', allow_duplicate=True),
    [Input('replay_tick', 'n_intervals')],
    [State('replay_time', 'value'), State('replay_speed', 'value'),
     State('replay_time', 'max')],
    prevent_initial_call=True)

my_app.clientside_callback(
    ClientsideFunction(namespace='replay', function_name='render'),
    Output('replay_graph', 'figure'),
    [Input('replay_time', 'value'), Input('replay_data', 'data'), Input('pick_drivers', 'value')])


#====================================== Phase V
if __name__ == '__main__':
    my_app.run(debug=False,
               port=8080,
               host='0.0.0.0')