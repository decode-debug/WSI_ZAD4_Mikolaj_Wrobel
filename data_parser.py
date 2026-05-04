import csv


class DataParser:
    def __init__(self, input_path):
        self.input_path = input_path
        self._data = []

    def read_csv(self):
        with open(self.input_path, 'r') as file:
            reader = csv.reader(file)
            self._data = list(reader)
        return self._data

    @staticmethod
    def write_csv(file_path, data):
        with open(file_path, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(data)

    @staticmethod
    def data_to_dict(data):
        headers = data[0]
        dict_list = []
        for row in data[1:]:
            row_dict = {headers[i]: row[i] for i in range(len(headers))}
            dict_list.append(row_dict)
        return dict_list

    @staticmethod
    def _is_numeric(value):
        try:
            float(value)
            return True
        except ValueError:
            return False

    def _is_valid_row(self, row, numeric_indices, text_indices, binary_index):
        for i in numeric_indices:
            if i >= len(row) or row[i].strip().lower() in ('nan', '') or not self._is_numeric(row[i].strip()):
                return False
        for i in text_indices:
            if i >= len(row) or row[i].strip().lower() in ('nan', '') or self._is_numeric(row[i].strip()):
                return False
        if binary_index is not None:
            if binary_index >= len(row) or row[binary_index].strip() not in ('0', '1'):
                return False
        return True

    def parse(self):
        csv_data = self.read_csv()
        csv_data = [row for row in csv_data if any(cell.strip() for cell in row)]
        if not csv_data:
            return []
        header = csv_data[0]
        data_rows = [row for row in csv_data[1:] if not ','.join(cell.strip() for cell in row) ==
                     ',Sensor_ID,Soil_Type,Sunlight_Hours,Water_Frequency,Fertilizer_Type,Temperature,Humidity,Daily_Light_Integral,Stem_Height_Change,Growth_Milestone']
        if not data_rows:
            return []
        first_data = data_rows[0]
        binary_index = len(header) - 1
        numeric_indices = [i for i, val in enumerate(first_data) if self._is_numeric(val.strip()) and i != binary_index]
        text_indices = [i for i, val in enumerate(first_data) if not self._is_numeric(val.strip()) and val.strip() != '']
        valid_rows = [row for row in data_rows if self._is_valid_row(row, numeric_indices, text_indices, binary_index)]
        dict_data = self.data_to_dict([header] + valid_rows)
        dict_data = self._remove_outliers(dict_data, numeric_indices, header, binary_index)
        return dict_data

    @staticmethod
    def _remove_outliers(dict_data, numeric_indices, header, binary_index):
        """Remove rows where any numeric feature (excluding the binary target) is outside 1.5*IQR."""
        if not dict_data:
            return dict_data
        num_keys = [header[i] for i in numeric_indices]
        for key in num_keys:
            values = [float(row[key]) for row in dict_data]
            n = len(values)
            sorted_vals = sorted(values)
            q1 = sorted_vals[int(n * 0.25)]
            q3 = sorted_vals[int(n * 0.75)]
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            dict_data = [row for row in dict_data if lower <= float(row[key]) <= upper]
        return dict_data

    def parse_and_save(self, output_path):
        dict_data = self.parse()
        self.write_csv(output_path, [list(dict_data[0].keys())] + [list(row.values()) for row in dict_data])
        return output_path
