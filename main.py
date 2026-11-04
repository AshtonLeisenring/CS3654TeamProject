#====================================== Phase I
import pandas as pd
import dash as dash
from dash import dcc, html, dash_table
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import plotly.express as px
import backend

# seaborn look for every plotly figure, like the Sep 24 class code
px.defaults.template = 'seaborn'

#================================
# Load df_slice from backend.py
# Nakul swaps in the real pipeline there
#================================
f1_df = backend.load_laps()
season_list = sorted(f1_df['season'].unique().tolist())
race_list = sorted(f1_df['race'].unique().tolist())
driver_list = sorted(f1_df['driver'].unique().tolist())
num_features = ['lap_time', 'speed', 'tire_life', 'track_temp', 'air_temp']


def slice_laps(season_pick, race_pick, driver_pick):
    df_slice = f1_df[(f1_df['season'] == season_pick) & (f1_df['race'] == race_pick)]
    if driver_pick:
        df_slice = df_slice[df_slice['driver'].isin(driver_pick)]
    return df_slice


#====================================== Phase II
my_app = dash.Dash('F1 Dashboard',
                   external_stylesheets=[dbc.themes.BOOTSTRAP],
                   suppress_callback_exceptions=True)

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
                    dcc.Dropdown(id='pick_season', options=season_list, value=season_list[-1], clearable=False),
                ], width=3),
                dbc.Col([
                    dbc.Label('Race'),
                    dcc.Dropdown(id='pick_race', options=race_list, value=race_list[0], clearable=False),
                ], width=3),
                dbc.Col([
                    dbc.Label('Drivers'),
                    dcc.Dropdown(id='pick_drivers', options=driver_list, value=driver_list, multi=True),
                ], width=6),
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
                                            {'label': 'Tire', 'value': 'tires'}],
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


filter_inputs = [Input('pick_season', 'value'),
           Input('pick_race', 'value'),
           Input('pick_drivers', 'value')]

#====================================== Phase IV
#================================
# callback for Overview
#================================
@my_app.callback(Output('summary', 'children'), filter_inputs)

def show_summary(season_pick, race_pick, driver_pick):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)
    card_vals = [('Total laps', len(f1_df)),
               ('Races', f1_df['race'].nunique()),
               ('Drivers', f1_df['driver'].nunique()),
               ('Seasons', f1_df['season'].nunique()),
               ('Laps in filter', len(df_slice))]
    card_list = [dbc.Col(dbc.Card(dbc.CardBody([html.H6(label_txt), html.H3(f'{label_num}')]),
                              className='text-center')) for label_txt, label_num in card_vals]
    return dbc.Row(card_list)


@my_app.callback(Output('stats_table', 'children'),
                 filter_inputs + [Input('stat_group', 'value')])

def show_stats(season_pick, race_pick, driver_pick, group_col):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)
    stat_df = df_slice.groupby(group_col)['lap_time'].agg(['count', 'mean', 'median', 'std']).round(3)
    stat_df.reset_index(inplace=True)
    return dash_table.DataTable(data=stat_df.to_dict('records'),
                                columns=[{'name': c, 'id': c} for c in stat_df.columns])


@my_app.callback(Output('corr_graph', 'figure'), filter_inputs)

def show_corr(season_pick, race_pick, driver_pick):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)
    # drop columns that never change, correlation is undefined for them
    keep_cols = [c for c in num_features if df_slice[c].std() > 0]
    corr_df = df_slice[keep_cols].corr().round(2)
    return px.imshow(corr_df, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)

#================================
# callback for Lap Times
#================================
@my_app.callback(Output('lap_graph', 'figure'), filter_inputs)

def show_laps(season_pick, race_pick, driver_pick):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)
    return px.line(df_slice, x='lap', y='lap_time', color='driver', title='Lap times through the race')

#================================
# callback for Consistency
#================================
@my_app.callback(Output('box_graph', 'figure'), filter_inputs)

def show_box(season_pick, race_pick, driver_pick):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)
    return px.box(df_slice, x='driver', y='lap_time', title='How consistent is each driver')

#================================
# callback for Tires
#================================
@my_app.callback(Output('tire_graph', 'figure'),
                 filter_inputs + [Input('tire_view', 'value')])

def show_tires(season_pick, race_pick, driver_pick, value):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)
    tire_df = df_slice['tires'].value_counts().reset_index()
    tire_df.columns = ['tire', 'laps']

    if value == 'Bar':
        fig_bar = px.bar(tire_df, x='tire', y='laps', color='tire', title='Laps on each tire')
        fig_bar.update_layout(xaxis={'categoryorder': 'total descending'})
        return fig_bar
    return px.pie(tire_df, names='tire', values='laps', title='Tire split')

#================================
# callback for Numerical Explorer
#================================
@my_app.callback(Output('explore_graph', 'figure'),
                 filter_inputs + [Input('pick_feature', 'value'),
                            Input('chart_type', 'value'),
                            Input('pick_x', 'value'),
                            Input('bins', 'value')])

def show_explorer(season_pick, race_pick, driver_pick, y_feat, plot_type, x_feat, bins):
    df_slice = slice_laps(season_pick, race_pick, driver_pick)

    if plot_type == 'Histogram':
        return px.histogram(df_slice, x=y_feat, nbins=bins, title=f'Distribution of {y_feat}')
    if plot_type == 'Box':
        return px.box(df_slice, x='driver', y=y_feat, title=f'{y_feat} by driver')
    return px.scatter(df_slice, x=x_feat, y=y_feat, color='tires', title=f'{y_feat} vs {x_feat}')

#================================
# callback for Analytics (clf_out from backend.py)
#================================
@my_app.callback(Output('analytics_output', 'children'),
                 [Input('analytics_view', 'value')])

def show_analytics(value):
    if value == 'PCA':
        pca_df, var_ratio = backend.get_pca()
        fig_scatter = px.scatter(pca_df, x='PC1', y='PC2', color='label', title='PCA: first two components')
        var_df = pd.DataFrame({'component': [f'PC{i + 1}' for i in range(len(var_ratio))],
                            'cumulative explained variance': pd.Series(var_ratio).cumsum()})
        fig_line = px.line(var_df, x='component', y='cumulative explained variance', markers=True,
                       title='Cumulative explained variance')
        return [dcc.Graph(figure=fig_scatter), dcc.Graph(figure=fig_line)]

    if value == 'LDA':
        lda_df = backend.get_lda()
        return dcc.Graph(figure=px.scatter(lda_df, x='LD1', y='LD2', color='tires',
                                           title='LDA: separation between tire compounds'))

    if value == 'K Means':
        cluster_df = backend.get_clusters()
        return dcc.Graph(figure=px.scatter(cluster_df, x='throttle_pct', y='braking_pct', color='cluster',
                                           hover_data=['driver'], title='Driving style clusters'))

    clf_out = backend.get_classification()
    fig_cm = px.imshow(clf_out['confusion'], text_auto=True,
                     labels={'x': 'Predicted', 'y': 'Actual'}, title='Confusion matrix')
    fig_imp = px.bar(clf_out['importance'], x='importance', y='feature', orientation='h',
                 title='Feature importance')
    return [html.H4(f"Tire compound classifier accuracy: {clf_out['accuracy']:.1%}"),
            dcc.Graph(figure=fig_cm),
            dcc.Graph(figure=fig_imp)]


#====================================== Phase V
if __name__ == '__main__':
    my_app.run(debug=False,
               port=8080,
               host='0.0.0.0')