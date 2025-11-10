import requests

ALLOWED_IPS = [
    "27.72.88.126",
    "27.79.231.169",
    "118.70.185.2",
    "118.70.181.155"

]
# 113.177.18.14
def get_current_public_ip():
    try:
        # Sử dụng API của ipify.org để lấy IP công cộng
        response = requests.get('https://api.ipify.org')
        if response.status_code == 200:
            return response.text
        else:
            print(f"Lỗi: Không thể lấy IP (Mã trạng thái: {response.status_code})")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Lỗi kết nối mạng: {e}")
        return None


def check_ip_for_attendance():
    current_ip = get_current_public_ip()
    if current_ip is None:
        print("\nTHẤT BẠI: Không thể xác định được địa chỉ IP hiện tại.")
        return False
    print(f"IP Công cộng hiện tại: {current_ip}")
    if current_ip in ALLOWED_IPS:
        print("THÀNH CÔNG: Địa chỉ IP HỢP LỆ! (Cho phép Điểm danh)")
        return True
    else:
        print(f"THẤT BẠI: KHÔNG HỢP LỆ! (IP {current_ip} không nằm trong Whitelist)")
        return False

if __name__ == "__main__":
    for i in range(10):
        is_allowed = check_ip_for_attendance()
        if is_allowed:
            print("Tiếp tục quy trình nhận diện khuôn mặt và ghi nhận điểm danh.")
        else:
            print("Từ chối điểm danh vì không đúng vị trí.")
        print("="*40)
