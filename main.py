
from dash import Dash, html, dcc, Input, Output
import plotly.express as px
import pandas as pd
import numpy as np
import random


# using fake data -  Five drivers and 20 laps


drivers = ['VER', 'NOR', 'LEC', 'HAM', 'PIA']
tires = ['SOFT', 'MEDIUM', 'HARD']

laps = []

for racer in drivers:
    for lap in range(1, 21):
        laps.append({
            'driver': racer,
            'lap': lap,
            'lap_time': round(random.uniform(92, 94), 3),
            'tires': random.choice(tires),
        })


race = pd.DataFrame(laps)
app = Dash(__name__)


app.layout = html.Div([
    html.H1('F1 Dashboard'),

    dcc.Tabs([
        dcc.Tab(label = 'Lap Times', children=[
            dcc.Dropdown(id = 'pick_drivers', options = drivers, value=['VER', 'NOR'], multi=True),
            dcc.Graph(id = 'lap_graph')

        ]),
        dcc.Tab(label = 'Consistency', children=[
            dcc.Graph(figure = px.box(race, x='driver', y='lap_time', title='How consistent is each driver')),
        ]),
        dcc.Tab(label='Tires', children=[
            dcc.RadioItems(id='tire_view', options=['Bar', 'Pie'],
                           value = 'Bar', inline=True),
            dcc.Graph(id='tire_graph'),
        ]),
    ]),
])

@app.callback(
    Output('lap_graph', 'figure'),
    Input('pick_drivers', 'value'),
)
def show_laps(chosen):
    subset = race[race['driver'].isin(chosen)]
    return px.line(subset, x='lap', y='lap_time', color='driver', title = 'Lap times through the race')

@app.callback(
    Output('tire_graph', 'figure'),
    Input('tire_view', 'value'),
)


def show_tires(view):
    tire_count = race['tires'].value_counts().reset_index()
    tire_count.columns = ['tire', 'laps']

    if view == 'Bar':
        return px.bar(tire_count, x='tire', y='laps', title='Laps on each tire')
    return px.pie(tire_count, names='tire', values='laps', title='Tire split')


if __name__ == "__main__":
    app.run(debug=True)