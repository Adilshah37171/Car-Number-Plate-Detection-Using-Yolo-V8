import csv
import cv2 as cv
import numpy as np
from scipy.interpolate import interp1d

def interpolate_for_missing_frames(data):
    frame_numbers = np.array([int(row['frame_nmb']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])
    car_bboxes = np.array([list(map(float, row['car_bbox'].strip('[]').split())) for row in data])
    license_plate_bboxes = np.array([list(map(float, row['plate_bbox'].strip('[]').split())) for row in data])

    interpolated_data = []
    car_id_set = np.unique(car_ids)

    for car in car_id_set:
        mask = car_ids == car
        frames_masked = frame_numbers[mask]
        car_bboxes_masked = car_bboxes[mask]
        plates_masked = license_plate_bboxes[mask]

        car_bboxes_interpolated = []
        plate_bboxes_interpolated = []

        for i in range(len(frames_masked)):
            frame = frames_masked[i]
            car_bbox = car_bboxes_masked[i]
            plate_bbox = plates_masked[i]

            if i > 0:
                prev_frame = frames_masked[i - 1]
                prev_car_bbox = car_bboxes_masked[i - 1]
                prev_plate_bbox = plates_masked[i - 1]

                if frame - prev_frame > 1:
                    frame_gap = frame - prev_frame
                    x = np.array([prev_frame, frame])
                    x_new = np.linspace(prev_frame, frame, num=frame_gap, endpoint=False)

                    interpolator_car = interp1d(x, np.vstack((prev_car_bbox, car_bbox)), axis=0, kind='linear')
                    interpolator_plate = interp1d(x, np.vstack((prev_plate_bbox, plate_bbox)), axis=0, kind='linear')

                    interpolated_car_bboxes = interpolator_car(x_new)
                    interpolated_plate_bboxes = interpolator_plate(x_new)

                    car_bboxes_interpolated.extend(interpolated_car_bboxes)
                    plate_bboxes_interpolated.extend(interpolated_plate_bboxes)

            car_bboxes_interpolated.append(car_bbox)
            plate_bboxes_interpolated.append(plate_bbox)

        for j in range(len(car_bboxes_interpolated)):
            frame_nmb = frames_masked[0] + j
            row = {
                'frame_nmb': frame_nmb,
                'car_id': str(car),
                'car_bbox': ' '.join(map(str, car_bboxes_interpolated[j])),
                'plate_bbox': ' '.join(map(str, plate_bboxes_interpolated[j])),
                'plate_bbox_score': '0',
                'license_nmb': '0',
                'license_nmb_score': '0'
            }

            original_row = [p for p in data if int(p['frame_nmb']) == frame_nmb and int(float(p['car_id'])) == car]
            if original_row:
                row.update({
                    'plate_bbox_score': original_row[0].get('plate_bbox_score', '0'),
                    'license_nmb': original_row[0].get('license_nmb', '0'),
                    'license_nmb_score': original_row[0].get('license_nmb_score', '0')
                })

            interpolated_data.append(row)

    return interpolated_data

# Load the CSV file
try:
    with open('test.csv', 'r') as f:
        reader = csv.DictReader(f)
        data = list(reader)
except FileNotFoundError:
    print("Error: 'test.csv' file not found. Please provide the correct file.")
    exit()

# Perform interpolation
interpolated = interpolate_for_missing_frames(data)

# Save the interpolated data to a new CSV file
header = ['frame_nmb', 'car_id', 'car_bbox', 'plate_bbox', 'plate_bbox_score', 'license_nmb', 'license_nmb_score']
with open('test_interpolated.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=header)
    writer.writeheader()
    writer.writerows(interpolated)

# Process the video and annotate frames
video_path = 'Traffic Video.mp4'
cap = cv.VideoCapture(video_path)

# Get video properties
fourcc = cv.VideoWriter_fourcc(*'mp4v')
fps = int(cap.get(cv.CAP_PROP_FPS))
width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

# Create a VideoWriter to save the output
output = cv.VideoWriter('output_with_bboxes.mp4', fourcc, fps, (width, height))

# Process video frame-by-frame
frame_number = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Filter interpolated data for the current frame
    frame_data = [row for row in interpolated if int(row['frame_nmb']) == frame_number]

    for row in frame_data:
        # Draw car bounding boxes
        car_bbox = list(map(int, map(float, row['car_bbox'].split())))
        cv.rectangle(frame, (car_bbox[0], car_bbox[1]), (car_bbox[2], car_bbox[3]), (0, 255, 0), 2)

        # Draw license plate bounding boxes
        plate_bbox = list(map(int, map(float, row['plate_bbox'].split())))
        cv.rectangle(frame, (plate_bbox[0], plate_bbox[1]), (plate_bbox[2], plate_bbox[3]), (255, 0, 0), 2)

        # Overlay license plate number
        license_nmb = row['license_nmb']
        cv.putText(frame, license_nmb, (car_bbox[0], car_bbox[1] - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Write the frame to output
    output.write(frame)
    frame_number += 1

# Release resources
cap.release()
output.release()
print("Processing completed. Output saved as 'output_with_bboxes.mp4'")
python "2ND .TEST.py"
