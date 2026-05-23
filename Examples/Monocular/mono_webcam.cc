/**
* This file is part of ORB-SLAM3.
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with ORB-SLAM3. If not, see <http://www.gnu.org/licenses/>.
*
* Webcam example for ORB-SLAM3
*/

#include <unistd.h>
#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include "System.h"

using namespace std;

int main(int argc, char **argv)
{
    if(argc != 3)
    {
        cerr << endl << "Usage: ./mono_webcam path_to_vocabulary path_to_settings" << endl;
        return 1;
    }

    cout << endl << "------- ORB-SLAM3 Webcam Example -------" << endl;
    
    // Open camera
    cv::VideoCapture cap(0); // 0 代表默认摄像头
    if(!cap.isOpened())
    {
        cerr << "Error: Cannot open camera" << endl;
        return -1;
    }

    // 设置分辨率
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    
    // 获取摄像头实际帧率
    double fps = cap.get(cv::CAP_PROP_FPS);
    if(fps <= 0) fps = 30; // 如果获取失败，默认30fps
    
    cout << "Camera opened successfully!" << endl;
    cout << "Resolution: " << cap.get(cv::CAP_PROP_FRAME_WIDTH) 
         << "x" << cap.get(cv::CAP_PROP_FRAME_HEIGHT) << endl;
    cout << "FPS: " << fps << endl;

    // Create SLAM system. It initializes all system threads and gets ready to process frames.
    // 注意：ORB_SLAM3 使用 ORB_SLAM3 命名空间
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::MONOCULAR, false);

    cout << "Start processing camera stream ..." << endl;
    cout << "Press 'q' or 'Q' to quit" << endl;

    // Main loop
    cv::Mat im;
    int frame_count = 0;
    double total_time = 0;
    
    while(true)
    {
        // Capture frame
        cap >> im;
        if(im.empty())
        {
            cerr << "Error: Empty frame captured!" << endl;
            continue;
        }

        // Generate timestamp
        double tframe = cv::getTickCount() / cv::getTickFrequency();
        
        // Start timing
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();

        // Display image
        cv::imshow("ORB-SLAM3 - Webcam", im);

        // Pass the image to SLAM system
        SLAM.TrackMonocular(im, tframe);
            
        // End timing
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();

        // Calculate processing time
        double ttrack = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count();
        frame_count++;
        total_time += ttrack;
        
        // Print stats every 10 frames
        if(frame_count % 10 == 0)
        {
            double avg_time = total_time / frame_count;
            cout << "Frame " << frame_count 
                 << " | Current: " << ttrack * 1000 << " ms"
                 << " | Avg: " << avg_time * 1000 << " ms"
                 << " | FPS: " << 1.0/avg_time << endl;
        }
        
        // Exit on 'q' or 'Q' key
        char key = cv::waitKey(1);
        if(key == 'q' || key == 'Q') break;
    }
    
    // Stop all threads and cleanup
    cv::destroyAllWindows();
    SLAM.Shutdown();
    
    cout << "Total frames processed: " << frame_count << endl;
    cout << "Average processing time: " << (total_time/frame_count)*1000 << " ms" << endl;
    cout << "SLAM system shutdown. Goodbye!" << endl;
    
    return 0;
}
