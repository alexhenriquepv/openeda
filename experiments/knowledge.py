"""Public domain knowledge, paraphrased from Zenodo 15712834; no error-condition scripts."""
ACTIVITIES = {
 1: {'name': 'Make a phone call', 'procedure': 'Go to the dining-room phone, find the requested number in the phone book, dial it, listen to the recorded cooking instructions and summarize them on a notepad.'},
 2: {'name': 'Wash hands', 'procedure': 'Use the kitchen sink, water and hand soap to wash hands, then dry with a paper towel. Leave the water controls off when finished.'},
 3: {'name': 'Prepare oatmeal', 'procedure': 'Follow the recorded instructions: measure water, put it in a pot and boil it, add oats, then serve in a bowl with raisins and brown sugar. Leave the burner off when finished.'},
 4: {'name': 'Eat and bring medication', 'procedure': 'Take the prepared oatmeal and the medication container to the dining room to eat. Sensor observations alone do not establish medication ingestion.'},
 5: {'name': 'Clean dishes', 'procedure': 'Take the used dishes to the kitchen sink and clean them using water and dish soap.'}
}
ITEMS = dict(zip([f'I{i:02}' for i in range(1,9)], ['oatmeal','raisins','brown sugar','bowl','measuring spoon','medication container','pot','phone book']))
SENSORS = {f'M{i:02}': {'meaning': 'PIR motion detector; location only as shown on the original floorplan, not inferred here', 'values': 'ON: motion detection starts; OFF: motion detection stops'} for i in range(1,27)}
SENSORS.update({s:{'meaning':n+' item sensor', 'values':'PRESENT: object on sensor; ABSENT: object not on sensor. Neither value proves use or ingestion.'} for s,n in ITEMS.items()})
ANALOG_MAPPING = {'AD1-A': 'stove burner', 'AD1-B': 'hot water', 'AD1-C': 'cold water'}
ANALOG_MAPPING_SOURCE = {'reference': 'Chen and Cook (2011), Energy Outlier Detection in Smart Environments, Figure 2 (PDF page 3)',
                         'url': 'https://eecs.wsu.edu/~cook/pubs/aaai11w1.pdf',
                         'note': 'Adopted over the inconsistent Zenodo textual description; matches the original cabinet diagram. No activation threshold is defined.'}
SENSORS.update({'D01':{'meaning':'kitchen cabinet door','values':'OPEN or CLOSE'},
 'AD1-A':{'meaning':ANALOG_MAPPING['AD1-A'],'values':'numeric level; no documented calibrated ON/OFF threshold'},
 'AD1-B':{'meaning':ANALOG_MAPPING['AD1-B'],'values':'numeric level; no documented calibrated ON/OFF threshold'},
 'AD1-C':{'meaning':ANALOG_MAPPING['AD1-C'],'values':'numeric level; no documented calibrated ON/OFF threshold'},
 'asterisk':{'meaning':'phone use sensor','values':'START/END observations; number dialed and call content are not provided'},
 'I09':{'documented_identity':False,'meaning':'undocumented item sensor appearing in the archive','values':'preserve raw values; do not assign an object'}})
LIMITATIONS = ('No reading is not evidence of no use. Last observed state is not necessarily the physical state at episode end. '
 'Analog levels have no calibrated switch threshold. Sensors do not establish soap use, number dialed, medication ingestion or all procedural steps. '
 'Episode end is provided externally. Times are relative seconds from the first retained observation, preserving order and intervals. '
 'Analog device identities follow sensor_documentation; their numeric readings remain uncalibrated levels. '
 'Every episode belongs to one of the five candidate activities. Do not infer cognitive diagnoses or experimental condition.')
