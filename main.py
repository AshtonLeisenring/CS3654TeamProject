import pandas as pd
import dash as dash
from dash import dcc, html
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output, State, ClientsideFunction
import plotly.express as px
import plotly.graph_objects as go
import backend

px.defaults.template = 'seaborn'



f1_df = backend.load_laps().round(2)
season_list = sorted(f1_df['season'].unique().tolist())
num_features = ['lap_time', 'speed', 'tire_life', 'track_temp', 'air_temp', 'sector1', 'sector2', 'sector3']
tire_list = ['SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET']
session_dates = f1_df.groupby(['season', 'race', 'session'])['date'].min().reset_index()
start_season = 2025
start_race = 'Chinese Grand Prix'
start_session = 'Race'


def races_in(season_pick):
    season_df = session_dates[session_dates['season'] == season_pick]
    return season_df.groupby('race')['date'].min().sort_values().index.tolist()

def sessions_in(season_pick, race_pick):
    race_df = session_dates[(session_dates['season'] == season_pick) & (session_dates['race'] == race_pick)]
    return race_df.sort_values('date')['session'].tolist()




def slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick, clean_only=False):
    df_slice = f1_df[(f1_df['season'] == season_pick) & (f1_df['race'] == race_pick)]
    if session_pick != 'All sessions':
        df_slice = df_slice[df_slice['session'] == session_pick]
    if lap_pick:
        df_slice = df_slice[(df_slice['lap'] >= lap_pick[0]) & (df_slice['lap'] <= lap_pick[1])]
    if driver_pick:
        df_slice = df_slice[df_slice['driver'].isin(driver_pick)]
    if clean_only:
        df_slice = df_slice[df_slice['is_clean']]
    return df_slice




def no_data_fig():
    fig = go.Figure()
    fig.update_layout(title='No laps for this filter', title_x=0.5)
    return fig


start_drivers = sorted(slice_laps(start_season, start_race, start_session, None, None)['driver'].unique())
start_last_lap = int(slice_laps(start_season, start_race, start_session, None, None)['lap'].max())


my_app = dash.Dash('F1 Dashboard', external_stylesheets=[dbc.themes.BOOTSTRAP],
                   suppress_callback_exceptions=True)
server = my_app.server




my_app.layout = html.Div([
    dbc.Navbar(dbc.Container([
        html.Img(src=my_app.get_asset_url('logo.svg'), height='36px'),
        dbc.NavbarBrand('F1 Lap Analytics Dashboard', className='ms-2'),
        dbc.Nav(dbc.DropdownMenu(label='Download', nav=True, in_navbar=True,
                                 children=[dbc.DropdownMenuItem('Filtered laps (CSV)', id='download_laps')]),
                className='ms-auto', navbar=True),
    ], fluid=True), color='dark', dark=True, className='mb-4'),
    dcc.Download(id='download_file'),

    dbc.Container([
        dbc.Card([
            dbc.CardHeader('Filters'),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([dbc.Label('Season'),
                             dcc.Dropdown(id='pick_season', options=season_list, value=start_season,
                                          clearable=False)], width=2),
                    dbc.Col([dbc.Label('Race'),
                             dcc.Dropdown(id='pick_race', options=races_in(start_season), value=start_race,
                                          clearable=False)], width=3),
                    dbc.Col([dbc.Label('Session'),
                             dcc.Dropdown(id='pick_session', value=start_session, clearable=False,
                                          options=['All sessions'] + sessions_in(start_season, start_race))],
                            width=2),
                    dbc.Col([dbc.Label('Drivers', id='drivers_label'),
                             dcc.Dropdown(id='pick_drivers', options=start_drivers, value=start_drivers,
                                          multi=True)], width=5),
                ]),
                html.Br(),
                dbc.Label('Lap range', id='laps_label'),
                dcc.RangeSlider(id='pick_laps', min=1, max=start_last_lap, step=1,
                                value=[1, start_last_lap]),
            ]),
        ], className='mb-4'),
        dbc.Tooltip('Charts only show the drivers picked here.', target='drivers_label'),
        dbc.Tooltip('Drag both ends to slice the data to a range of laps.', target='laps_label'),

        dbc.Tabs(id='f1_tabs', active_tab='overview', children=[
            dbc.Tab(label='Overview', tab_id='overview'),
            dbc.Tab(label='Lap Times', tab_id='laps'),
            dbc.Tab(label='Consistency', tab_id='consistency'),
            dbc.Tab(label='Tires', tab_id='tires'),
            dbc.Tab(label='Numerical Explorer', tab_id='explorer'),
            dbc.Tab(label='Analytics', tab_id='analytics'),
            dbc.Tab(label='Race Replay', tab_id='replay'),
        ]),
        html.Div(id='layout', className='mt-3 mb-5'),
    ], fluid=True),
])





overview_layout = html.Div([
    html.Div(id='summary'),
    html.Br(),
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader('Descriptive statistics of lap time'),
            dbc.CardBody([
                dbc.RadioItems(id='stat_group', value='driver', inline=True,
                               options=[{'label': 'Driver', 'value': 'driver'},
                                        {'label': 'Team', 'value': 'team'},
                                        {'label': 'Tire', 'value': 'tires'},
                                        {'label': 'Session', 'value': 'session'}]),
                html.Br(),
                dbc.Spinner(html.Div(id='stats_table')),
            ]),
        ]), width=6),
        dbc.Col(dbc.Card([
            dbc.CardHeader('Correlation matrix'),
            dbc.CardBody(dbc.Spinner(dcc.Graph(id='corr_graph'))),
        ]), width=6),
    ]),
])

laps_layout = html.Div([
    dbc.Spinner(dcc.Graph(id='lap_graph')),
])

consistency_layout = html.Div([
    dbc.RadioItems(id='box_group', value='driver', inline=True,
                   options=[{'label': 'Driver', 'value': 'driver'},
                            {'label': 'Tire', 'value': 'tires'},
                            {'label': 'Team', 'value': 'team'}]),
    dbc.Spinner(dcc.Graph(id='box_graph')),
])

tires_layout = html.Div([
    dbc.RadioItems(id='tire_view', value='group', inline=True,
                   options=[{'label': 'Grouped bar', 'value': 'group'},
                            {'label': 'Stacked bar', 'value': 'stack'},
                            {'label': 'Pie', 'value': 'pie'}]),
    dbc.Checklist(id='tire_pick', value=tire_list, inline=True,
                  options=[{'label': x, 'value': x} for x in tire_list]),
    dbc.Spinner(dcc.Graph(id='tire_graph')),
])

explorer_layout = html.Div([
    dbc.Row([
        dbc.Col([dbc.Label('Feature'),
                 dbc.Select(id='pick_feature', value='lap_time',
                            options=[{'label': x, 'value': x} for x in num_features])], width=4),
        dbc.Col([dbc.Label('Plot type'),
                 dbc.RadioItems(id='plot_type', value='Histogram', inline=True,
                                options=[{'label': 'Histogram', 'value': 'Histogram'},
                                         {'label': 'Scatter', 'value': 'Scatter'},
                                         {'label': 'Box', 'value': 'Box'}])], width=4),
        dbc.Col([dbc.Label('Scatter x axis'),
                 dbc.Select(id='pick_x', value='tire_life',
                            options=[{'label': x, 'value': x} for x in num_features])], width=4),
    ]),
    html.Br(),
    dbc.Label('Number of bins'),
    dcc.Slider(id='bins', min=10, max=60, step=10, value=30),
    dbc.Spinner(dcc.Graph(id='explore_graph')),
])

analytics_layout = html.Div([
    dbc.RadioItems(id='analytics_view', value='PCA', inline=True,
                   options=[{'label': 'PCA', 'value': 'PCA'},
                            {'label': 'LDA', 'value': 'LDA'},
                            {'label': 'K Means', 'value': 'K Means'},
                            {'label': 'Classification', 'value': 'Classification'}]),
    dbc.Spinner(html.Div(id='analytics_output')),
])

replay_layout = html.Div([
    html.Div(id='replay_message'),
    html.Div(id='replay_body', children=[
        dbc.Row([
            dbc.Col(dbc.Button('▶ Play', id='replay_play', n_clicks=0, color='primary'), width='auto'),
            dbc.Col(dcc.Dropdown(id='replay_speed', value=10, clearable=False, style={'width': '110px'},
                                 options=[{'label': f'{x}x', 'value': x} for x in [1, 2, 5, 10, 20, 50]]),
                    width='auto'),
        ], className='mb-2'),
        dcc.Slider(id='replay_time', min=0, max=1, value=0, step=0.5, updatemode='drag',
                   allow_direct_input=False),
        dcc.Graph(id='replay_graph', style={'height': '720px'}, config={'displayModeBar': False}),
    ]),
    dcc.Store(id='replay_data'),
    dcc.Interval(id='replay_tick', interval=100, disabled=True),
])

@my_app.callback(Output('layout', 'children'),
                 [Input('f1_tabs', 'active_tab')])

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





@my_app.callback([Output('pick_race', 'options'), Output('pick_race', 'value')],
                 [Input('pick_season', 'value')],
                 [State('pick_race', 'value')])

def update_races(season_pick, race_now):
    race_options = races_in(season_pick)
    if race_now not in race_options:
        race_now = race_options[0]
    return race_options, race_now


@my_app.callback([Output('pick_session', 'options'), Output('pick_session', 'value')],
                 [Input('pick_season', 'value'), Input('pick_race', 'value')],
                 [State('pick_session', 'value')])

def update_sessions(season_pick, race_pick, session_now):
    session_options = sessions_in(season_pick, race_pick)
    if session_now not in session_options:
        session_now = 'Race' if 'Race' in session_options else 'All sessions'
    return ['All sessions'] + session_options, session_now




@my_app.callback([Output('pick_drivers', 'options'), Output('pick_drivers', 'value'),
                  Output('pick_laps', 'max'), Output('pick_laps', 'value')],
                 [Input('pick_season', 'value'), Input('pick_race', 'value'), Input('pick_session', 'value')])



def update_drivers(season_pick, race_pick, session_pick):
    race_laps = slice_laps(season_pick, race_pick, session_pick, None, None)
    driver_options = sorted(race_laps['driver'].dropna().unique())
    last_lap = int(race_laps['lap'].max())
    return driver_options, driver_options, last_lap, [1, last_lap]


filter_inputs = [Input('pick_season', 'value'),
                 Input('pick_race', 'value'),
                 Input('pick_session', 'value'),
                 Input('pick_drivers', 'value'),
                 Input('pick_laps', 'value')]









@my_app.callback(Output('download_file', 'data'),
                 [Input('download_laps', 'n_clicks')],
                 [State('pick_season', 'value'), State('pick_race', 'value'), State('pick_session', 'value'),
                  State('pick_drivers', 'value'), State('pick_laps', 'value')],
                 prevent_initial_call=True)

def download_laps(n_clicks, season_pick, race_pick, session_pick, driver_pick, lap_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick).round(2)
    return dcc.send_data_frame(df_slice.to_csv, 'f1_laps.csv', index=False)







@my_app.callback(Output('summary', 'children'), filter_inputs)

def show_summary(season_pick, race_pick, session_pick, driver_pick, lap_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick)
    clean_df = df_slice[df_slice['is_clean']]
    card_vals = [('Total laps', len(f1_df)),
                 ('Races', f1_df['race'].nunique()),
                 ('Drivers', f1_df['driver'].nunique()),
                 ('Seasons', f1_df['season'].nunique()),
                 ('Laps in filter', len(df_slice)),
                 ('Clean laps in filter', len(clean_df))]
    card_list = [dbc.Col(dbc.Card(dbc.CardBody([html.H6(name), html.H3(f'{num:,}')]), className='text-center'))
                 for name, num in card_vals]
    badge_row = html.Div([
        'Mean lap time ', dbc.Badge(f"{clean_df['lap_time'].mean():.2f} s", color='primary', className='me-3'),
        'Fastest lap ', dbc.Badge(f"{clean_df['lap_time'].min():.2f} s", color='success', className='me-3'),
        'Mean track temp ', dbc.Badge(f"{df_slice['track_temp'].mean():.2f} °C", color='warning'),
    ], className='mt-3')
    return [dbc.Row(card_list), badge_row]






@my_app.callback(Output('stats_table', 'children'),
                 filter_inputs + [Input('stat_group', 'value')])

def show_stats(season_pick, race_pick, session_pick, driver_pick, lap_pick, group_col):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick, clean_only=True)
    stat_df = df_slice.groupby(group_col)['lap_time'].agg(['count', 'mean', 'median', 'std']).round(2)
    stat_df = stat_df.fillna('n/a')
    stat_df.reset_index(inplace=True)
    return dbc.Table.from_dataframe(stat_df, striped=True, bordered=True, hover=True, size='sm')






@my_app.callback(Output('corr_graph', 'figure'), filter_inputs)

def show_corr(season_pick, race_pick, session_pick, driver_pick, lap_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick, clean_only=True)
    if len(df_slice) < 3:
        return no_data_fig()
    corr_df = df_slice[num_features].corr()
    fig_corr = px.imshow(corr_df, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                         title='Correlation between numerical features')
    fig_corr.update_layout(title_x=0.5, xaxis_title='Feature', yaxis_title='Feature')
    return fig_corr






@my_app.callback(Output('lap_graph', 'figure'), filter_inputs)

def show_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick, clean_only=True)
    if df_slice.empty:
        return no_data_fig()
    fig_laps = px.line(df_slice.sort_values('lap'), x='lap', y='lap_time', color='driver',
                       title=f'Lap times: {race_pick} {season_pick}')
    fig_laps.update_layout(title_x=0.5, xaxis_title='Lap', yaxis_title='Lap time (s)')
    return fig_laps






@my_app.callback(Output('box_graph', 'figure'),
                 filter_inputs + [Input('box_group', 'value')])

def show_box(season_pick, race_pick, session_pick, driver_pick, lap_pick, box_col):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick, clean_only=True)
    if df_slice.empty:
        return no_data_fig()
    fig_box = px.box(df_slice, x=box_col, y='lap_time', color=box_col, title=f'Lap time by {box_col}')
    fig_box.update_layout(title_x=0.5, xaxis_title=box_col, yaxis_title='Lap time (s)')
    return fig_box









@my_app.callback(Output('tire_graph', 'figure'),
                 filter_inputs + [Input('tire_view', 'value'), Input('tire_pick', 'value')])

def show_tires(season_pick, race_pick, session_pick, driver_pick, lap_pick, tire_view, tire_pick):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick)
    df_slice = df_slice[df_slice['tires'].isin(tire_pick)]
    if df_slice.empty:
        return no_data_fig()
    if tire_view == 'pie':
        tire_df = df_slice['tires'].value_counts().reset_index()
        tire_df.columns = ['tire', 'laps']
        fig_pie = px.pie(tire_df, names='tire', values='laps', title='Share of laps on each tire')
        fig_pie.update_traces(texttemplate='%{label}<br>%{percent:.2%}')
        fig_pie.update_layout(title_x=0.5)
        return fig_pie
    team_tire_df = df_slice.groupby(['team', 'tires']).size().reset_index(name='laps')
    fig_bar = px.bar(team_tire_df, x='team', y='laps', color='tires', barmode=tire_view, text='laps',
                     title='Laps on each tire per team')
    fig_bar.update_layout(xaxis={'categoryorder': 'total descending'})
    fig_bar.update_layout(title_x=0.5, xaxis_title='Team', yaxis_title='Laps')
    return fig_bar









@my_app.callback(Output('explore_graph', 'figure'),
                 filter_inputs + [Input('pick_feature', 'value'), Input('plot_type', 'value'),
                                  Input('pick_x', 'value'), Input('bins', 'value')])

def show_explorer(season_pick, race_pick, session_pick, driver_pick, lap_pick, y_feat, plot_type, x_feat, bins):
    df_slice = slice_laps(season_pick, race_pick, session_pick, driver_pick, lap_pick, clean_only=True)
    if df_slice.empty:
        return no_data_fig()
    if plot_type == 'Histogram':
        fig_hist = px.histogram(df_slice, x=y_feat, color='tires', nbins=bins, title=f'Distribution of {y_feat}')
        fig_hist.update_layout(title_x=0.5, xaxis_title=y_feat, yaxis_title='Number of laps')
        return fig_hist
    if plot_type == 'Box':
        fig_feat_box = px.box(df_slice, x='driver', y=y_feat, color='driver', title=f'{y_feat} by driver')
        fig_feat_box.update_layout(title_x=0.5, xaxis_title='Driver', yaxis_title=y_feat)
        return fig_feat_box
    fig_dots = px.scatter(df_slice, x=x_feat, y=y_feat, color='tires', title=f'{y_feat} vs {x_feat}')
    fig_dots.update_layout(title_x=0.5, xaxis_title=x_feat, yaxis_title=y_feat)
    return fig_dots







@my_app.callback(Output('analytics_output', 'children'),
                 [Input('analytics_view', 'value')])

def show_analytics(value):
    summary = backend.get_analytics_summary()

    if value == 'PCA':
        pca_df, var_ratio = backend.get_pca()
        fig_pca = px.scatter(pca_df, x='PC1', y='PC2', color='label', opacity=0.5,
                             title='PCA: first two components')
        fig_pca.update_layout(title_x=0.5, xaxis_title='PC1', yaxis_title='PC2')
        var_df = pd.DataFrame({'component': [f'PC{i + 1}' for i in range(len(var_ratio))],
                               'cumulative': pd.Series(var_ratio).cumsum().round(2)})
        fig_var = px.line(var_df, x='component', y='cumulative', markers=True, text='cumulative',
                          title='Cumulative explained variance')
        fig_var.update_traces(textposition='top center')
        fig_var.update_layout(title_x=0.5, xaxis_title='Number of components',
                              yaxis_title='Cumulative explained variance')
        loadings = pd.DataFrame(summary['pca']['loadings']).round(2)
        return [dcc.Graph(figure=fig_pca),
                dcc.Graph(figure=fig_var),
                dbc.Table.from_dataframe(loadings, striped=True, bordered=True, size='sm')]

    elif value == 'LDA':
        fig_lda = px.scatter(backend.get_lda(), x='LD1', y='LD2', color='tires', opacity=0.5,
                             title='LDA: separation between tire compounds')
        fig_lda.update_layout(title_x=0.5, xaxis_title='LD1', yaxis_title='LD2')
        return [html.H5(['LDA accuracy ', dbc.Badge(f"{summary['lda']['test_accuracy']:.2%}")]),
                dcc.Graph(figure=fig_lda)]

    elif value == 'K Means':
        cluster_df = backend.get_clusters()
        fig_km = px.scatter(cluster_df, x='throttle_pct', y='braking_pct', color='cluster',
                            hover_data=['driver', 'event_name'], title='Driving style clusters')
        fig_km.update_layout(title_x=0.5, xaxis_title='Full throttle vs field (%)',
                             yaxis_title='Braking vs field (%)')
        return dcc.Graph(figure=fig_km)

    elif value == 'Classification':
        clf_out = backend.get_classification()
        fig_cm = px.imshow(clf_out['confusion'], text_auto=True, title='Confusion matrix')
        fig_cm.update_layout(title_x=0.5, xaxis_title='Predicted', yaxis_title='Actual')
        fig_imp = px.bar(clf_out['importance'].sort_values('importance').round(2), x='importance', y='feature',
                         orientation='h', text='importance', title='Feature importance')
        fig_imp.update_layout(title_x=0.5, xaxis_title='Importance', yaxis_title='Feature')
        return [html.H5(['Classifier accuracy ', dbc.Badge(f"{clf_out['accuracy']:.2%}")]),
                dcc.Graph(figure=fig_cm),
                dcc.Graph(figure=fig_imp)]







@my_app.callback([Output('replay_data', 'data'), Output('replay_message', 'children'),
                  Output('replay_body', 'style'), Output('replay_time', 'min'),
                  Output('replay_time', 'max'), Output('replay_time', 'value')],
                 [Input('pick_season', 'value'), Input('pick_race', 'value'), Input('pick_session', 'value')])

def load_replay(season_pick, race_pick, session_pick):
    replay = backend.get_replay(season_pick, race_pick, session_pick)
    if replay is None:
        return None, html.P('Replays are available for 2025 races.'), {'display': 'none'}, 0, 1, 0
    title = html.H5(f'{season_pick} {race_pick}')
    return replay, title, {}, replay['t_start'], replay['t_end'], replay['t_start']




my_app.clientside_callback(
    ClientsideFunction(namespace='replay', function_name='togglePlay'),
    [Output('replay_tick', 'disabled'), Output('replay_play', 'children')],
    [Input('replay_play', 'n_clicks'), Input('replay_data', 'data')],
    [State('replay_tick', 'disabled')])

my_app.clientside_callback(
    ClientsideFunction(namespace='replay', function_name='advance'),
    Output('replay_time', 'value', allow_duplicate=True),
    [Input('replay_tick', 'n_intervals')],
    [State('replay_time', 'value'), State('replay_speed', 'value'), State('replay_time', 'max')],
    prevent_initial_call=True)

my_app.clientside_callback(
    ClientsideFunction(namespace='replay', function_name='render'),
    Output('replay_graph', 'figure'),
    [Input('replay_time', 'value'), Input('replay_data', 'data'), Input('pick_drivers', 'value')])








if __name__ == '__main__':
    my_app.run(debug=False,
               port=8080,
               host='0.0.0.0')
