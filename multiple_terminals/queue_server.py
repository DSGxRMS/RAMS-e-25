from multiprocessing.managers import BaseManager
from multiprocessing import Queue

perception_queue = Queue()   # perception → environment_model
env_queue = Queue()          # environment_model → visualizer

class QueueManager(BaseManager):
    pass

QueueManager.register('get_perception_queue', callable=lambda: perception_queue)
QueueManager.register('get_env_queue', callable=lambda: env_queue)

if __name__ == '__main__':
    manager = QueueManager(address=('localhost', 50000), authkey=b'racecar')
    server = manager.get_server()
    print("Queue server running...")
    server.serve_forever()