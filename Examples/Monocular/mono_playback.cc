/**
 * mono_playback.cpp
 * 
 * 执行：./Examples/Monocular/mono_playback Vocabulary/ORBvoc.txt ./Examples/Monocular/playback.yaml ./visual_path
 */

#include "play_back_mode.h"
#include <thread>
#include <mutex>
#include <queue>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <opencv2/opencv.hpp>


using namespace std;
class SafeQueue {
    queue<pair<cv::Mat, double>> q;
    mutex mtxlock;
    condition_variable condvar;
    const int MAX_SIZE = 3; 

	public:
		void push(cv::Mat img, double timestamp) {
			unique_lock<mutex> lock(mtxlock);
			if(q.size() >= MAX_SIZE) {
				q.pop();
				//cout << "queue is full,first frame off" << endl;
				return;
			}
			q.push({img.clone(), timestamp});
			condvar.notify_one();
		}

		bool pop(cv::Mat &img, double &timestamp, int timeout_ms = 10) {
	        unique_lock<mutex> lock(mtxlock);
	        if(condvar.wait_for(lock, chrono::milliseconds(timeout_ms),[this]{ return !q.empty(); })) {
	            auto &item = q.front();
	            img = item.first.clone();
	            timestamp = item.second;
	            q.pop();
	            return true;
	        	}
       		return false;
       }

		int size(){
			lock_guard<mutex> lock(mtxlock);
			return q.size();
		}
};



SafeQueue frameQueue;
atomic<bool> g_bexiting{false};
PlaybackLocalizer* g_localizer = nullptr;

void CaptureDisplayThread(){
	// Open camera
   	cv::VideoCapture cap(4,cv::CAP_V4L2); 
   	if(!cap.isOpened())
   	{
		cerr << "Error: Cannot open camera" << endl;
		g_bexiting = true;
		return;
   	}

   	cap.set(cv::CAP_PROP_FRAME_WIDTH, 320);
   	cap.set(cv::CAP_PROP_FRAME_HEIGHT, 240);
   
   	double fps = cap.get(cv::CAP_PROP_FPS);
   	if(fps <= 0) fps = 30;

   	//对比度增强
 	cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
 	clahe->setClipLimit(2.0);
	clahe->setTilesGridSize(cv::Size(8,8));

	//========added=========0316
	double baseTime = 0.0;			//基准时间
	double fixTimestamp;

	//Main Loop
   	cv::Mat frame;
   	int frameCount = 0;

	while(!g_bexiting){
		cap >> frame;
		if(frame.empty())
		{
			cerr << "Error: Empty frame captured!" << endl;
			continue;
		}

		cv::Mat gray;
		cv::cvtColor(frame,gray, cv::COLOR_BGR2GRAY);

		cv::Mat enhanced;
		clahe->apply(gray,enhanced);
		
		
		if(frameCount == 0 && baseTime == 0.0){
			baseTime = (double)cv::getTickCount() / cv::getTickFrequency();
		}

		fixTimestamp = baseTime + frameCount * 0.033;

		cv::imshow("ORB-SLAM3: Playback",frame);
		
		frameQueue.push(enhanced, fixTimestamp);

		frameCount++;

		if(frameCount % 30 == 0){
			cout << "Frame:" << frameCount << " queue size:"<< frameQueue.size()<<endl;
		}

		// 键盘处理
        char key = cv::waitKey(1);
        if(key == 'v' || key == 'V') {
            if(g_localizer && g_localizer->IsLocalized()) {
                float x,y,yaw;
                float lateral_err,yaw_err;
                double dist_tg;
                g_localizer->GetCurrentPose(x,y,yaw);
                g_localizer->GetDeviations(lateral_err,yaw_err,dist_tg);
                
                cout << "\n------state------"<<endl;
                cout << "position : ("<<x<<","<<y<<")"<<endl;
                cout << "yaw :"<<yaw<<" rad"<<endl;
                cout << "distance to dest :"<<dist_tg<<endl;
            }
        }
        
        if(key == 'q' || key == 'Q') {
            g_bexiting = true;
            break;
        }
	}
	cv::destroyAllWindows();
}


void LocalizationThread(){
	cv::Mat frame;
	double timestamp;

	while(!g_bexiting){
		if(frameQueue.pop(frame,timestamp,100)){
			auto start = chrono::steady_clock::now();

			g_localizer->ProcessFrame(frame);

			auto end = chrono::steady_clock::now();
			int processTime	= chrono::duration_cast<chrono::milliseconds>(end-start).count();

			if(g_localizer && g_localizer->IsLocalized()){
				float x,y,yaw;
				float lateral_err,yaw_err;
				double dist_to_target;

				g_localizer->GetCurrentPose(x, y, yaw);
				g_localizer->GetDeviations(lateral_err, yaw_err, dist_to_target);

				int target_id = g_localizer->GetTargetID();
				int current_id = g_localizer->GetCurrentID();

				cout << "[POSE]"<<x<<","<<y<<","<<yaw<<endl;
				cout << "[ERROR]"<<lateral_err<<","<<yaw_err<<","<<dist_to_target<<endl;
				cout << "[ID]"<<current_id<<","<<target_id<<endl;

				if(dist_to_target < 0.5){
					cout << "[MATCHED]"<<dist_to_target<<endl;
				}

				if(dist_to_target < 0.1){
					cout << "[TARGET_REACHED]"<<endl;
				}

				cout.flush();
				
				}else{
					static int notlocalizedCount = 0;
					notlocalizedCount++;

					if(notlocalizedCount % 30 == 0){
						cout << "[NOT_LOCALIZED]Waiting for localization..."<<endl;
						cout.flush();
					}
				}
			if(processTime > 50){
				cout << "定位处理时间："<<processTime<<"ms"<<endl;
			}
		}
	}
}

int main(int argc, char **argv)
{
   	if(argc != 4)
   	{
		cerr << endl << "Usage: ./mono_playback path_to_vocabulary path_to_settings visual_Path" << endl;
		return 1;
   	}
   	string vocabPath = argv[1];
    string settingaPath = argv[2];
   	string visualPathDir = argv[3];

    cout << endl << "------- ORB-SLAM3 Test Example -------" << endl;

    PlaybackLocalizer localizer(vocabPath,settingaPath);
   
    if(!localizer.LoadVisualPath(visualPathDir)){
		 cerr << "Main:visual path load failed"<<endl;
		 return -1;
    }

    g_localizer = &localizer;

    cout << "Start play back,please move like the path you save" << endl;
    cout << "Press 'Q' or 'q' to quit" << endl;

	thread capturethread(CaptureDisplayThread);
	thread localizethread(LocalizationThread);

	capturethread.join();
	localizethread.join();

	cout << "Shutting down..."<<endl;
    return 0;
}
